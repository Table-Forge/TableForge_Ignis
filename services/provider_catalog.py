from typing import Dict, List

PROVIDER_CATALOG: List[Dict] = [
    {
        "provider": "gemini",
        "name": "Google Gemini",
        "models": [
            {"id": "gemini-3.8-flash", "name": "Gemini 3.8 Flash"},
            {"id": "gemini-3.7-flash", "name": "Gemini 3.7 Flash"},
            {"id": "gemini-3.6-flash", "name": "Gemini 3.6 Flash"},
            {"id": "gemini-3.5-flash", "name": "Gemini 3.5 Flash"},
            {"id": "gemini-3.5-flash-lite", "name": "Gemini 3.5 Flash-Lite"},
            {"id": "gemini-3.1-flash-lite", "name": "Gemini 3.1 Flash-Lite"},
            {"id": "gemini-2.5-flash", "name": "Gemini 2.5 Flash"},
            {"id": "gemini-2.5-flash-lite", "name": "Gemini 2.5 Flash-Lite"},
        ],
    },
    {
        "provider": "groq",
        "name": "Groq",
        "models": [
            {"id": "llama-3.3-70b-versatile", "name": "Llama 3.3 70B Versatile"},
            {"id": "llama-3.1-8b-instant", "name": "Llama 3.1 8B Instant"},
        ],
    },
]

PROVIDER_NAMES: Dict[str, str] = {entry["provider"]: entry["name"] for entry in PROVIDER_CATALOG}
