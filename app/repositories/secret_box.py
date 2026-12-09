import base64
import hashlib
import logging
from typing import Optional

from cryptography.fernet import Fernet, InvalidToken

logger = logging.getLogger("ignis.secret_box")

ENCRYPTED_PREFIX = "enc:v1:"


class SecretBox:
    def __init__(self, secret: Optional[str]) -> None:
        cleaned = (secret or "").strip()
        if cleaned:
            digest = hashlib.sha256(cleaned.encode("utf-8")).digest()
            self._fernet: Optional[Fernet] = Fernet(base64.urlsafe_b64encode(digest))
        else:
            self._fernet = None
            logger.warning("IGNIS_CONFIG_SECRET não definida: as chaves dos provedores serão gravadas sem criptografia.")

    @property
    def enabled(self) -> bool:
        return self._fernet is not None

    def seal(self, plain_text: str) -> str:
        if self._fernet is None:
            return plain_text
        return ENCRYPTED_PREFIX + self._fernet.encrypt(plain_text.encode("utf-8")).decode("ascii")

    def open(self, stored: Optional[str]) -> Optional[str]:
        if not stored:
            return None
        if not stored.startswith(ENCRYPTED_PREFIX):
            return stored
        if self._fernet is None:
            logger.error("Chave criptografada na configuração, mas IGNIS_CONFIG_SECRET não está definida; a chave será ignorada.")
            return None
        try:
            return self._fernet.decrypt(stored[len(ENCRYPTED_PREFIX):].encode("ascii")).decode("utf-8")
        except InvalidToken:
            logger.error("Não foi possível decifrar uma chave de provedor: IGNIS_CONFIG_SECRET difere da usada ao gravar.")
            return None
