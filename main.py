import hashlib
import hmac
import os
import httpx
from fastapi import BackgroundTasks, FastAPI, HTTPException, Request, Response
from openai import AsyncOpenAI
from rag import search_knowledge_base

app = FastAPI(title="WhatsApp RAG Chatbot")

WHATSAPP_TOKEN = os.environ.get("WHATSAPP_TOKEN", "")
PHONE_NUMBER_ID = os.environ.get("PHONE_NUMBER_ID", "")
VERIFY_TOKEN = os.environ.get("VERIFY_TOKEN", "")
APP_SECRET = os.environ.get("APP_SECRET", "")
GRAPH_API_VERSION = "v26.0"

openai_client = AsyncOpenAI(api_key=os.environ.get("OPENAI_API_KEY"))


def verify_meta_signature(raw_body: bytes, signature_header: str | None) -> bool:
    """Verify X-Hub-Signature-256 using your Meta App Secret."""
    if not APP_SECRET:
        return True
    if not signature_header or not signature_header.startswith("sha256="):
        return False

    expected = hmac.new(
        APP_SECRET.encode("utf-8"), raw_body, hashlib.sha256
    ).hexdigest()
    received = signature_header.removeprefix("sha256=")
    return hmac.compare_digest(expected, received)


@app.get("/")
async def health_check():
    return {"status": "ok", "service": "whatsapp-rag-bot"}


@app.get("/webhook")
async def verify_webhook(request: Request):
    """Meta Webhook Verification Handshake."""
    params = request.query_params
    mode = params.get("hub.mode")
    token = params.get("hub.verify_token")
    challenge = params.get("hub.challenge")

    if mode == "subscribe" and token == VERIFY_TOKEN and challenge:
        return Response(content=challenge, media_type="text/plain", status_code=200)

    raise HTTPException(status_code=403, detail="Verification token mismatch")


@app.post("/webhook")
async def handle_webhook(request: Request, background_tasks: BackgroundTasks):
    """Receive incoming WhatsApp messages and process RAG asynchronously."""
    raw_body = await request.body()
    signature = request.headers.get("X-Hub-Signature-256")

    if not verify_meta_signature(raw_body, signature):
        raise HTTPException(status_code=401, detail="Invalid signature")

    payload = await request.json()

    if payload.get("object") == "whatsapp_business_account":
        for entry in payload.get("entry", []):
            for change in entry.get("changes", []):
                value = change.get("value", {})
                messages = value.get("messages", [])
                for message in messages:
                    background_tasks.add_task(process_incoming_message, message)

    # Return 200 immediately so Meta does not retry while RAG + LLM runs
    return {"status": "received"}


async def process_incoming_message(message: dict):
    sender = message.get("from")
    message_id = message.get("id")
    msg_type = message.get("type")

    if not sender or not message_id:
        return

    await mark_message_as_read(message_id)

    if msg_type != "text":
        await send_whatsapp_text(
            sender, "I currently answer text questions only. Please send a text message."
        )
        return

    user_text = message.get("text", {}).get("body", "").strip()
    if not user_text:
        return

    try:
        # 1. Retrieve relevant context from your database
        retrieved_context = await search_knowledge_base(user_text)

        # 2. Generate grounded answer via OpenAI Responses API
        ai_response = await openai_client.responses.create(
            model="gpt-5.5",
            instructions=(
                "You are a concise, helpful WhatsApp assistant. "
                "Answer the user's question strictly using the provided Database Context. "
                "If the answer is not in the context, say you do not have that information "
                "and offer to connect them with a human agent. Keep replies brief and readable on mobile.Format all answers for WhatsApp: convert any Markdown tables from the context into clean bulleted lists or bold key-value lines, and always write URLs as plain full links (e.g., https://example.com) rather than [text](url) Markdown links"
            ),
            input=(
                f"Database Context:\n{retrieved_context}\n\n"
                f"User Question:\n{user_text}"
            ),
        )

        reply_text = ai_response.output_text.strip()
        await send_whatsapp_text(sender, reply_text)

    except Exception as exc:
        print(f"Error handling message {message_id}: {exc}")
        await send_whatsapp_text(
            sender, "Sorry, I ran into a temporary issue checking our records. Please try again shortly."
        )


async def send_whatsapp_text(to: str, text: str):
    url = f"https://graph.facebook.com/{GRAPH_API_VERSION}/{PHONE_NUMBER_ID}/messages"
    headers = {
        "Authorization": f"Bearer {WHATSAPP_TOKEN}",
        "Content-Type": "application/json",
    }
    body = {
        "messaging_product": "whatsapp",
        "recipient_type": "individual",
        "to": to,
        "type": "text",
        "text": {"body": text},
    }
    async with httpx.AsyncClient(timeout=15.0) as client:
        resp = await client.post(url, headers=headers, json=body)
        if resp.is_error:
            print(f"WhatsApp API error {resp.status_code}: {resp.text}")


async def mark_message_as_read(message_id: str):
    url = f"https://graph.facebook.com/{GRAPH_API_VERSION}/{PHONE_NUMBER_ID}/messages"
    headers = {
        "Authorization": f"Bearer {WHATSAPP_TOKEN}",
        "Content-Type": "application/json",
    }
    body = {
        "messaging_product": "whatsapp",
        "status": "read",
        "message_id": message_id,
    }
    async with httpx.AsyncClient(timeout=10.0) as client:
        await client.post(url, headers=headers, json=body)
