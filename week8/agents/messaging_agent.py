import os
import logging
import requests
from litellm import completion

from agents.deals import Opportunity
from agents.agent import Agent

pushover_url = "https://api.pushover.net/1/messages.json"


class MessagingAgent(Agent):
    name = "Messaging Agent"
    color = Agent.WHITE

    # Force OpenAI + GPT-5 (no Anthropic, no fallback)
    MODEL = "openai/gpt-5"
    PROVIDER = "openai"

    def __init__(self):
        self.log("Messaging Agent is initializing")

        # --- REQUIRED: OpenAI key ---
        if not os.getenv("OPENAI_API_KEY"):
            raise RuntimeError(
                "OPENAI_API_KEY is not set. "
                "Run: setx OPENAI_API_KEY \"sk-...\" and restart."
            )

        # --- Optional: Pushover ---
        self.pushover_user = os.getenv("PUSHOVER_USER", "")
        self.pushover_token = os.getenv("PUSHOVER_TOKEN", "")

        self.log("Messaging Agent initialized using GPT-5 (OpenAI)")

    def push(self, text: str):
        """
        Send a Push Notification using the Pushover API
        """
        if not self.pushover_user or not self.pushover_token:
            self.log("Pushover not configured, skipping push")
            return

        payload = {
            "user": self.pushover_user,
            "token": self.pushover_token,
            "message": text,
            "sound": "cashregister",
        }

        requests.post(pushover_url, data=payload)
        self.log("Push notification sent")

    def alert(self, opportunity: Opportunity):
        """
        Send a short alert without LLM
        """
        text = (
            f"Deal Alert! Price=${opportunity.deal.price:.2f}, "
            f"Estimate=${opportunity.estimate:.2f}, "
            f"Discount=${opportunity.discount:.2f}: "
            f"{opportunity.deal.product_description[:30]}... "
            f"{opportunity.deal.url}"
        )
        self.push(text)
        self.log("Messaging Agent alert completed")

    def craft_message(
        self,
        description: str,
        deal_price: float,
        estimated_true_value: float,
    ) -> str:
        """
        Generate a marketing-style push message using GPT-5
        """
        user_prompt = (
            "Write a short, exciting 2–3 sentence push notification "
            "alerting the user about this great deal.\n\n"
            f"Item Description: {description}\n"
            f"Offered Price: {deal_price}\n"
            f"Estimated True Value: {estimated_true_value}\n\n"
            "Respond ONLY with the notification text."
        )

        response = completion(
            model=self.MODEL,
            provider=self.PROVIDER,
            messages=[
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.7,
        )

        return response.choices[0].message.content.strip()

    def notify(
        self,
        description: str,
        deal_price: float,
        estimated_true_value: float,
        url: str,
    ):
        """
        Full LLM-powered notification
        """
        self.log("Messaging Agent is using GPT-5 to craft the message")

        text = self.craft_message(
            description, deal_price, estimated_true_value
        )

        final_text = f"{text[:200]}... {url}"
        self.push(final_text)

        self.log("Messaging Agent notification completed")
