import os
import logging

from mistralai.client import MistralClient


def main() -> None:
    api_key = os.environ.get("MISTRAL_API_KEY")
    if not api_key:
        raise RuntimeError("MISTRAL_API_KEY is not set")

    model = os.environ.get("MISTRAL_EMBED_MODEL", "mistral-embed")
    client = MistralClient(api_key=api_key)

    try:
        resp = client.embeddings(model=model, input=["hello world"])  # type: ignore[arg-type]
        print("Embeddings response type:", type(resp))
        print("Data present:", getattr(resp, "data", None) is not None)
        if getattr(resp, "data", None) is None:
            raise RuntimeError("Embeddings response missing 'data' field")
        print("Smoke test OK")
    except Exception as exc:  # noqa: BLE001
        logging.error("Mistral embeddings smoke test failed: %s", exc)
        raise


if __name__ == "__main__":
    main()


