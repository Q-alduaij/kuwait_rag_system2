import logging
import re
from typing import Any, Dict, List, Optional

import requests
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    pipeline,
)

from config.settings import settings

logger = logging.getLogger(__name__)


class DeepSeekClient:
    """Lightweight client for DeepSeek's chat-completions API."""

    def __init__(self, api_key: str, api_url: str, model: str, timeout: int = 30):
        if not api_key:
            raise ValueError("DeepSeek API key is required")

        self.api_url = api_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update(
            {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            }
        )

    def generate(
        self,
        messages: List[Dict[str, str]],
        temperature: float,
        max_tokens: int,
        top_p: float,
    ) -> str:
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "top_p": top_p,
        }

        response = self.session.post(
            self.api_url,
            json=payload,
            timeout=self.timeout,
        )

        if response.status_code >= 400:
            raise ValueError(f"DeepSeek API error {response.status_code}: {response.text}")

        data = response.json()
        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError) as exc:
            raise ValueError(f"Unexpected DeepSeek response: {data}") from exc

        return content.strip()


class LocalLLMGenerator:
    """LLM generator that can use a local model or the DeepSeek API."""

    def __init__(self):
        self.model = None
        self.tokenizer = None
        self.pipeline = None
        self.deepseek_client: Optional[DeepSeekClient] = None
        self.use_deepseek = False
        self.is_initialized = False

        self.fallback_responses = {
            "legal": "هذا سؤال قانوني يتطلب تحليل القوانين الكويتية.",
            "religious": "هذا سؤال ديني يتطلب الرجوع إلى المصادر الإسلامية.",
            "historical": "هذا سؤال تاريخي عن الكويت أو المنطقة.",
            "cultural": "هذا سؤال عن الثقافة والتراث الكويتي.",
            "general": "شكرًا لسؤالك. أحتاج إلى مزيد من المعلومات للإجابة بدقة.",
        }

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.optimization_config = self._get_optimization_config()

        self._initialize_model()

    def _get_optimization_config(self) -> Dict[str, Any]:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )

        return {
            "quantization_config": bnb_config,
            "device_map": "auto",
            "torch_dtype": torch.float16,
            "trust_remote_code": True,
            "low_cpu_mem_usage": True,
            "max_memory": self._get_memory_mapping(),
        }

    def _get_memory_mapping(self) -> Dict:
        if torch.cuda.is_available():
            return {0: "40GB", "cpu": "80GB"}
        return {"cpu": "120GB"}

    def _initialize_model(self) -> None:
        # Prefer DeepSeek when explicitly requested via settings.
        if settings.USE_DEEPSEEK_LLM and settings.DEEPSEEK_API_KEY:
            try:
                logger.info("🌐 Initializing DeepSeek API client...")
                self.deepseek_client = DeepSeekClient(
                    api_key=settings.DEEPSEEK_API_KEY,
                    api_url=settings.DEEPSEEK_API_URL,
                    model=settings.DEEPSEEK_MODEL,
                    timeout=settings.DEEPSEEK_TIMEOUT,
                )
                self.use_deepseek = True
                self.is_initialized = True
                logger.info("✅ DeepSeek client initialized successfully")
                return
            except Exception as api_error:
                logger.error("❌ DeepSeek initialization failed: %s", api_error)
                logger.info("⏬ Falling back to local model initialization")
                self.use_deepseek = False

        try:
            logger.info("🚀 Initializing local LLM...")
            model_path = self._select_model()
            logger.info("📦 Loading model from: %s", model_path)

            self.tokenizer = AutoTokenizer.from_pretrained(
                model_path,
                trust_remote_code=True,
            )
            self.model = AutoModelForCausalLM.from_pretrained(
                model_path,
                **self.optimization_config,
            )
            self.pipeline = pipeline(
                "text-generation",
                model=self.model,
                tokenizer=self.tokenizer,
                device=self.device,
                **settings.LOCAL_LLM_PARAMS,
            )

            self.is_initialized = True
            logger.info("✅ Local LLM initialized successfully")
        except Exception as local_error:
            logger.error("❌ Failed to initialize local LLM: %s", local_error)
            self._setup_fallback()

    def _select_model(self) -> str:
        model_priority = [
            settings.LOCAL_LLM_PATH,
            "aubmindlab/aragpt2-base",
            "marefa-nlp/marefa-bert-base",
            "UBC-NLP/MARBERT",
        ]
        for model_path in model_priority:
            if model_path and model_path != "path/to/your/local/model":
                return model_path
        return "gpt2"

    def _setup_fallback(self) -> None:
        logger.warning("🔄 Falling back to heuristic responses")
        self.is_initialized = False

    def generate_answer(self, question: str, context: str, query_type: str = "general") -> str:
        if self.use_deepseek and self.deepseek_client:
            return self._generate_with_deepseek(question, context, query_type)

        if not self.is_initialized:
            return self._fallback_answer(query_type)

        try:
            prompt = self._build_arabic_prompt(question, context, query_type)
            response = self.pipeline(
                prompt,
                max_new_tokens=settings.LOCAL_LLM_PARAMS["max_tokens"],
                temperature=settings.LOCAL_LLM_PARAMS["temperature"],
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id,
                num_return_sequences=1,
            )[0]["generated_text"]

            answer = response[len(prompt) :].strip()
            answer = self._post_process_arabic(answer)
            logger.info("✅ Local LLM generated answer: %s...", answer[:100])
            return answer
        except Exception as generation_error:
            logger.error("❌ Local LLM generation failed: %s", generation_error)
            return self._fallback_answer(query_type)

    def _generate_with_deepseek(self, question: str, context: str, query_type: str) -> str:
        try:
            messages = self._build_deepseek_messages(question, context, query_type)
            response_text = self.deepseek_client.generate(
                messages=messages,
                temperature=settings.LOCAL_LLM_PARAMS["temperature"],
                max_tokens=settings.LOCAL_LLM_PARAMS["max_tokens"],
                top_p=settings.LOCAL_LLM_PARAMS["top_p"],
            )
            answer = self._post_process_arabic(response_text)
            logger.info("✅ DeepSeek generated answer: %s...", answer[:100])
            return answer
        except Exception as api_error:
            logger.error("❌ DeepSeek generation failed: %s", api_error)
            return self._fallback_answer(query_type)

    def _build_arabic_prompt(self, question: str, context: str, query_type: str) -> str:
        base_prompt = """
        أنت مساعد خبير متخصص في المعلومات الكويتية. استخدم المعلومات التالية للإجابة على السؤال بدقة وأمانة.

        المعلومات المتاحة:
        {context}

        السؤال: {question}

        تعليمات مهمة:
        - اذكر المصادر عندما تكون متوفرة
        - كن دقيقًا في المعلومات القانونية والدينية
        - استخدم اللغة العربية الفصحى
        - إذا لم تكن متأكدًا، قل أنك لا تعرف بدلاً من التخمين

        الإجابة:
        """.format(
            context=context,
            question=question,
        )

        type_instructions = {
            "legal": "\nملاحظة: هذا سؤال قانوني - كن دقيقًا في ذكر المواد والقوانين.",
            "religious": "\nملاحظة: هذا سؤال ديني - التزم بالمصادر الإسلامية المعتمدة.",
            "historical": "\nملاحظة: هذا سؤال تاريخي - قدم التواريخ والسياق بدقة.",
            "cultural": "\nملاحظة: هذا سؤال ثقافي - ركز على التراث الكويتي الأصيل.",
        }

        return (base_prompt + type_instructions.get(query_type, "")).strip()

    def _build_deepseek_messages(self, question: str, context: str, query_type: str) -> List[Dict[str, str]]:
        system_prompt = (
            "أنت مساعد خبير متخصص في المعلومات القانونية والدينية والثقافية عن الكويت. "
            "اعتمد على السياق المرسل لتقديم إجابة دقيقة ومحايدة باللغة العربية الفصحى، "
            "واذكر المصادر عندما تكون متاحة، وتجنّب التخمين."
        )
        type_instructions = {
            "legal": "ركز على النصوص القانونية الكويتية واذكر أرقام المواد عند الإمكان.",
            "religious": "استند إلى المصادر الإسلامية المعتمدة واذكر المرجع.",
            "historical": "قدّم السياق التاريخي والتواريخ بدقة.",
            "cultural": "سلّط الضوء على العادات والتراث الكويتي الأصيل.",
        }

        user_message = (
            f"السياق:\n{context}\n\n"
            f"السؤال: {question}\n\n"
            "التعليمات:\n"
            "- إذا لم تجد الإجابة في السياق، فاذكر ذلك صراحةً.\n"
            "- استخدم اللغة العربية الفصحى.\n"
        )
        if query_type in type_instructions:
            user_message += f"- {type_instructions[query_type]}\n"

        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message.strip()},
        ]

    def _post_process_arabic(self, text: str) -> str:
        text = re.sub(r"(.)\1{3,}", r"\1", text)
        text = text.replace("..", "۔").replace("...", "…")
        text = text.strip()
        if text and text[-1] not in ["۔", ".", "!", "؟"]:
            text += "۔"
        return text

    def _fallback_answer(self, query_type: str) -> str:
        fallback = self.fallback_responses.get(query_type, self.fallback_responses["general"])
        return fallback + " (النظام في وضع الاستعداد)"

    def get_model_info(self) -> Dict[str, Any]:
        if self.use_deepseek and self.deepseek_client:
            return {
                "status": "initialized",
                "provider": "deepseek",
                "api_url": settings.DEEPSEEK_API_URL,
                "model": settings.DEEPSEEK_MODEL,
                "max_tokens": settings.LOCAL_LLM_PARAMS["max_tokens"],
            }

        if not self.is_initialized:
            return {"status": "not_initialized", "fallback_mode": True}

        return {
            "status": "initialized",
            "provider": "local",
            "model_path": str(self.model.config.name_or_path),
            "device": self.device,
            "max_tokens": settings.LOCAL_LLM_PARAMS["max_tokens"],
            "optimizations": ["4-bit_quantization", "memory_mapping"],
        }
