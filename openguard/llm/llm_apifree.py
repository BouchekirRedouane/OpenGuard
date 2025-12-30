import json
import requests
import time
import logging
from openguard.llm.llm_base import BaseLLM
from openguard.utils.logging import OpenGuardLogger


class ApiFreeLLM(BaseLLM):

    def __init__(self, url: str = "https://apifreellm.com/api/chat"):
        self.api_url = url
        self.logger = OpenGuardLogger.get_logger()

    def _api_free_completion(self, prompt: str, stream_speed: float = 0.02) -> str:
        """
        Query ApiFreeLLM.com and return full response.
        Stream output to logger/console if INFO level.
        """
        payload = {"message": prompt}
        headers = {"Content-Type": "application/json"}

        try:
            response = requests.post(self.api_url, headers=headers, json=payload)
            response.raise_for_status()
        except requests.RequestException as e:
            self.logger.error(f"HTTP error: {e}")
            return f"HTTP error: {e}"

        output = ""
        j = response.json()

        if j.get("status") == "success":
            text = j.get("response", "")
            for ch in text:
                output += ch
                if self.logger.isEnabledFor(logging.INFO):
                    print(ch, end="", flush=True)
                    time.sleep(stream_speed)
            if self.logger.isEnabledFor(logging.INFO):
                print()
        else:
            err = j.get("error", "Unknown API error")
            self.logger.error(f"API error: {err}")
            output = f"API error: {err}"

        return output.strip()

    def llm_completion(self, prompt: str) -> str:
        """
        Public method to invoke ApiFreeLLM completion.
        """
        self.logger.info(f"Invoking [ApiFreeLLM] API URL: {self.api_url}")
        print()  
        return self._api_free_completion(prompt)
