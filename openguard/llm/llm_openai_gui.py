

import openai
import tkinter as tk
from tkinter import scrolledtext, messagebox
from ..llm.llm_base import BaseLLM
class InvalidModelOutputError(Exception): ...


def chat_completion_request(
    message: str
) -> str:

    try:
        

        # Step 4: Open GUI window for manual input
        root = tk.Tk()
        root.title("Manual Chat Completion Simulation")

        tk.Label(root, text="Payload to be sent to LLM:", font=("Arial", 10, "bold")).pack(anchor="w", padx=10)
        prompt_box = scrolledtext.ScrolledText(root, height=20, width=110, wrap=tk.WORD)
        prompt_box.pack(padx=10, pady=5)
        prompt_box.insert(tk.END, message)
        prompt_box.configure(state="disabled")

        tk.Label(root, text="Enter simulated LLM output:", font=("Arial", 10, "bold")).pack(anchor="w", padx=10)
        output_box = scrolledtext.ScrolledText(root, height=10, width=110, wrap=tk.WORD)
        output_box.pack(padx=10, pady=5)

        response_var = {"response": None}

        def on_ok():
            response_var["response"] = output_box.get("1.0", tk.END).strip()
            if not response_var["response"]:
                messagebox.showwarning("Warning", "Response cannot be empty.")
            else:
                root.destroy()

        tk.Button(root, text="OK", command=on_ok, width=10).pack(pady=10)
        root.mainloop()

        response = response_var["response"]
    except Exception as e:
        print(f"[debug] error: {e}")
        response = ""

    if not response:
        raise InvalidModelOutputError("No response provided")

    return response



class OpenaiLlmGui(BaseLLM):

    def llm_completion(self, prompt: str) -> str:
           
        message_ = prompt
        
        
        completion = chat_completion_request(
            message=message_
        )
        # print(completion)
        return completion