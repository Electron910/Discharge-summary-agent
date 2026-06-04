import os
import json
import time
from typing import Optional
from dotenv import load_dotenv

load_dotenv()


class LLMClient:
    def __init__(self, provider: Optional[str] = None, api_key: Optional[str] = None,
                 model: Optional[str] = None):
        self.provider = provider or os.getenv("LLM_PROVIDER", "anthropic")
        self.api_key = api_key or os.getenv("LLM_API_KEY", "")
        self.model = model or os.getenv("LLM_MODEL", self._default_model())
        self.client = None
        self._init_client()
        self.total_calls = 0
        self.total_tokens = 0

    def _default_model(self) -> str:
        defaults = {
            "anthropic": "claude-sonnet-4-20250514",
            "openai": "gpt-4o",
            "gemini": "gemini-flash-latest",
        }
        return defaults.get(self.provider, "claude-sonnet-4-20250514")

    def _init_client(self):
        if self.provider == "anthropic":
            import anthropic
            self.client = anthropic.Anthropic(api_key=self.api_key)
        elif self.provider == "openai":
            import openai
            self.client = openai.OpenAI(api_key=self.api_key)
        elif self.provider == "gemini":
            from google import genai
            self.client = genai.Client(api_key=self.api_key)

    def call(self, system_prompt: str, user_prompt: str,
             json_mode: bool = False, max_retries: int = 3,
             temperature: float = 0.1) -> str:
        last_error = None
        for attempt in range(max_retries):
            try:
                result = self._make_call(system_prompt, user_prompt, json_mode, temperature)
                self.total_calls += 1
                return result
            except Exception as e:
                error_str = str(e)
                last_error = e
                if attempt < max_retries - 1:
                    if "429" in error_str or "RESOURCE_EXHAUSTED" in error_str:
                        print("Rate limit hit during agent reasoning. Sleeping for 60 seconds...")
                        time.sleep(60)
                    else:
                        wait = (attempt + 1) * 2
                        time.sleep(wait)
        print(f"LLM Call failed completely: {last_error}")
        raise RuntimeError(f"LLM call failed after {max_retries} attempts: {last_error}")

    def _make_call(self, system_prompt: str, user_prompt: str,
                   json_mode: bool, temperature: float) -> str:
        if self.provider == "anthropic":
            return self._call_anthropic(system_prompt, user_prompt, json_mode, temperature)
        elif self.provider == "openai":
            return self._call_openai(system_prompt, user_prompt, json_mode, temperature)
        elif self.provider == "gemini":
            return self._call_gemini(system_prompt, user_prompt, json_mode, temperature)
        else:
            raise ValueError(f"Unsupported LLM provider: {self.provider}")

    def _call_anthropic(self, system_prompt: str, user_prompt: str,
                        json_mode: bool, temperature: float) -> str:
        response = self.client.messages.create(
            model=self.model,
            max_tokens=8192,
            temperature=temperature,
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
        )
        text = response.content[0].text
        if json_mode:
            text = self._extract_json_block(text)
        return text

    def _call_openai(self, system_prompt: str, user_prompt: str,
                     json_mode: bool, temperature: float) -> str:
        kwargs = {
            "model": self.model,
            "temperature": temperature,
            "max_tokens": 8192,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        response = self.client.chat.completions.create(**kwargs)
        return response.choices[0].message.content

    def _call_gemini(self, system_prompt: str, user_prompt: str,
                     json_mode: bool, temperature: float) -> str:
        from google import genai
        from google.genai import types

        config_dict = {
            "temperature": temperature,
            "max_output_tokens": 8192,
            "system_instruction": system_prompt,
        }
        if json_mode:
            config_dict["response_mime_type"] = "application/json"
            
        config = types.GenerateContentConfig(**config_dict)
        response = self.client.models.generate_content(
            model=self.model,
            contents=user_prompt,
            config=config,
        )
        return response.text

    def _extract_json_block(self, text: str) -> str:
        if "```json" in text:
            start = text.index("```json") + 7
            end = text.index("```", start)
            return text[start:end].strip()
        if "```" in text:
            start = text.index("```") + 3
            end = text.index("```", start)
            return text[start:end].strip()
        text = text.strip()
        for i, ch in enumerate(text):
            if ch in ("{", "["):
                text = text[i:]
                break
        return text

    def transcribe_images(self, image_bytes_list: list[bytes]) -> list[str]:
        """
        Takes a list of image bytes and uses the LLM Vision capabilities to perform OCR.
        Currently only fully implemented for Gemini.
        Returns a list of transcribed strings corresponding to each image.
        """
        if not image_bytes_list:
            return ""
            
        system_prompt = (
            "You are a highly precise clinical Optical Character Recognition (OCR) engine. "
            "Your task is to transcribe the text from these clinical document pages EXACTLY as written. "
            "Do not summarize, interpret, or add any hallucinated information. "
            "Maintain the structure of tables and lists as best as you can using plain text.\n"
            "Return a JSON array of strings, where each string is the transcribed text of the corresponding image in the sequence provided."
        )

        if self.provider == "gemini":
            from google import genai
            from google.genai import types
            
            contents = []
            for img_bytes in image_bytes_list:
                contents.append(types.Part.from_bytes(data=img_bytes, mime_type="image/jpeg"))
                
            config = types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=0.0
            )

            # Implement retry backoff specific for heavy vision calls
            max_retries = 10
            # Use gemini-flash-lite-latest for OCR because it has an active free tier quota
            fast_ocr_model = "gemini-flash-lite-latest"
            
            for attempt in range(max_retries):
                try:
                    response = self.client.models.generate_content(
                        model=fast_ocr_model,
                        contents=contents,
                        config=config
                    )
                    return response.text
                except Exception as e:
                    error_str = str(e)
                    print(f"Vision OCR failed (Attempt {attempt+1}/{max_retries}): {e}")
                    if attempt < max_retries - 1:
                        if "429" in error_str or "RESOURCE_EXHAUSTED" in error_str:
                            print("Rate limit hit. Sleeping for 60 seconds...")
                            time.sleep(60)
                        else:
                            time.sleep(10 * (attempt + 1))
            return ""
        else:
            # Fallback for other providers if vision is not implemented
            print(f"Vision OCR is not currently supported for provider '{self.provider}'.")
            return ""

    def describe_image(self, image_bytes: bytes, ext: str) -> str:
        """
        Uses LLM Vision to describe a single image (e.g. embedded charts, graphs, or body maps).
        """
        if not image_bytes:
            return ""
            
        system_prompt = (
            "You are a clinical assistant analyzing an image embedded in a medical document. "
            "Please provide a detailed, accurate description of what the image shows. "
            "If it is a chart, graph, or body map, describe the key findings, markings, or data points. "
            "If it contains text, transcribe the important text. "
            "Do not hallucinate or guess medical diagnoses not present in the image."
        )

        if self.provider == "gemini":
            from google import genai
            from google.genai import types
            
            mime_type = "image/png" if "png" in ext.lower() else "image/jpeg"
            content = types.Part.from_bytes(data=image_bytes, mime_type=mime_type)
                
            config = types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=0.1
            )

            max_retries = 10
            model = "gemini-flash-lite-latest"
            
            for attempt in range(max_retries):
                try:
                    response = self.client.models.generate_content(
                        model=model,
                        contents=[content],
                        config=config
                    )
                    return response.text
                except Exception as e:
                    error_str = str(e)
                    print(f"Vision Description failed (Attempt {attempt+1}/{max_retries}): {e}")
                    if attempt < max_retries - 1:
                        if "429" in error_str or "RESOURCE_EXHAUSTED" in error_str:
                            time.sleep(60)
                        else:
                            time.sleep(10 * (attempt + 1))
            return "Failed to analyze image due to API errors."
        else:
            return "Vision analysis not supported for this provider."

    def detect_patient_boundaries(self, page_texts: list[str]) -> list[dict]:
        if not page_texts:
            return [{"patient_name": "Unknown", "start_page": 0, "end_page": 0}]

        system_prompt = (
            "You are a medical records router. Your job is to analyze the text of consecutive pages "
            "from a medical document and determine if the document contains records for multiple distinct patients.\n"
            "Return a JSON array of objects, where each object represents a continuous block of pages for a specific patient.\n"
            "Each object MUST have these exact keys:\n"
            "- \"patient_name\": The name of the patient (or \"Unknown\" if it cannot be found).\n"
            "- \"start_page\": The 0-indexed page number where this patient's records start.\n"
            "- \"end_page\": The 0-indexed page number where this patient's records end (inclusive).\n"
            "Example output:\n"
            "[\n"
            "  {\"patient_name\": \"John Doe\", \"start_page\": 0, \"end_page\": 2},\n"
            "  {\"patient_name\": \"Jane Smith\", \"start_page\": 3, \"end_page\": 5}\n"
            "]\n"
            "If the entire document belongs to one patient, return a single object spanning all pages."
        )

        prompt_parts = []
        for i, text in enumerate(page_texts):
            prompt_parts.append(f"--- PAGE {i} ---\n{text}\n")

        user_prompt = "\n".join(prompt_parts)

        try:
            response = self.call(system_prompt, user_prompt, json_mode=True, temperature=0.0)
            data = json.loads(response)
            if isinstance(data, list):
                return data
            elif isinstance(data, dict) and "patients" in data:
                return data["patients"]
            else:
                print(f"Warning: Unexpected JSON format from boundary detection: {data}")
                return [{"patient_name": "Unknown", "start_page": 0, "end_page": len(page_texts) - 1}]
        except Exception as e:
            print(f"Failed to detect patient boundaries: {e}")
            return [{"patient_name": "Unknown", "start_page": 0, "end_page": len(page_texts) - 1}]
