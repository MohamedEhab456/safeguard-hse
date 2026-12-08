import json
import urllib.request
import urllib.error

MODEL = "qwen2.5:1.5b"
API_URL = "http://localhost:11434/api/chat"

messages = [
    {
        "role": "system",
        "content": (
            "You are a local AI assistant for a security monitoring platform. "
            "Answer in Arabic unless asked otherwise. "
            "Never claim that an event happened unless evidence is provided."
        )
    }
]

def ask_agent(question):
    messages.append({"role": "user", "content": question})

    payload = {
        "model": MODEL,
        "messages": messages,
        "stream": False
    }

    request = urllib.request.Request(
        API_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST"
    )

    try:
        with urllib.request.urlopen(request, timeout=180) as response:
            result = json.loads(response.read().decode("utf-8"))

        answer = result["message"]["content"]
        messages.append({"role": "assistant", "content": answer})
        return answer

    except urllib.error.URLError as error:
        messages.pop()
        return (
            "تعذر الاتصال بـ Ollama. تأكد أن البرنامج يعمل. "
            f"التفاصيل: {error}"
        )
    except (KeyError, ValueError, TimeoutError) as error:
        messages.pop()
        return f"حصل خطأ أثناء معالجة الرد: {error}"

def main():
    print("=" * 48)
    print("Local AI Security Agent")
    print(f"Model: {MODEL}")
    print("اكتب exit للخروج.")
    print("=" * 48)

    while True:
        question = input("\nأنت: ").strip()

        if question.lower() in ("exit", "quit", "خروج"):
            print("تم إغلاق الوكيل.")
            break

        if not question:
            continue

        print("\nالوكيل: ", end="", flush=True)
        print(ask_agent(question))

if __name__ == "__main__":
    main()
