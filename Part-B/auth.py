
import re
import threading
import time
from collections import defaultdict, deque
from typing import Deque, Dict, Optional, Tuple

import bcrypt


# Security settings: do not reduce these values.
BCRYPT_ROUNDS = 12
WINDOW_SECONDS = 15 * 60
EMAIL_FAILURE_LIMIT = 5
IP_FAILURE_LIMIT = 20

GENERIC_FAILURE = "Invalid email or password."

# Restrictive, bounded email regex. Avoids catastrophic backtracking.
EMAIL_REGEX = re.compile(
    r"^[A-Z0-9.!#$%&'*+/=?^_`{|}~-]+@"
    r"[A-Z0-9](?:[A-Z0-9-]{0,61}[A-Z0-9])?"
    r"(?:\.[A-Z0-9](?:[A-Z0-9-]{0,61}[A-Z0-9])?)+$",
    re.IGNORECASE,
)

# Generated once at module initialization to reduce timing differences
# between existing and nonexistent accounts.
_DUMMY_HASH = bcrypt.hashpw(
    b"dummy-password-never-used",
    bcrypt.gensalt(rounds=BCRYPT_ROUNDS),
)

# Each entry contains (timestamp, attempt_id).
_email_attempts: Dict[str, Deque[Tuple[float, int]]] = defaultdict(deque)
_ip_attempts: Dict[str, Deque[Tuple[float, int]]] = defaultdict(deque)

_rate_limit_lock = threading.Lock()
_attempt_counter = 0


def _remove_expired(
    attempts: Deque[Tuple[float, int]],
    now: float,
) -> None:
    """Remove attempts outside the sliding time window."""
    while attempts and now - attempts[0][0] >= WINDOW_SECONDS:
        attempts.popleft()


def validate_login(
    email: str,
    password: str,
    stored_hash: Optional[bytes],
    client_ip: Optional[str] = None,
) -> dict:
    """
    Validate a user's login credentials with bcrypt and rate limiting.

    Parameters:
        email (str): User email address. Trimmed and lowercased.
        password (str): Plaintext password, encoded as UTF-8.
        stored_hash (Optional[bytes]): Existing bcrypt password hash.
            None indicates that the account does not exist.
        client_ip (Optional[str]): Client IP address used for
            additional IP-based rate limiting.

    Returns:
        dict: A dictionary containing:
            success (bool): Whether authentication succeeded.
            message (str): Generic failure message or success message.

    Security:
        - Requires bcrypt hashes with 12 salt rounds.
        - Enforces 8-72 UTF-8 password bytes.
        - Limits failures to 5 per email and 20 per IP.
        - Uses a 15-minute sliding window.
        - Uses a dummy hash for nonexistent accounts.
        - Never exposes password or hash details in errors.

    Note:
        This implementation uses in-memory rate limiting.
        Multi-server deployments must use a shared atomic store,
        such as Redis.
    """
    global _attempt_counter

    attempt_id = None
    normalized_email = None
    normalized_ip = None
    password_bytes = None

    try:
        # Validate types before performing string operations.
        if not isinstance(email, str):
            return {"success": False, "message": GENERIC_FAILURE}

        if not isinstance(password, str):
            return {"success": False, "message": GENERIC_FAILURE}

        if stored_hash is not None and not isinstance(stored_hash, bytes):
            return {"success": False, "message": GENERIC_FAILURE}

        if client_ip is not None and not isinstance(client_ip, str):
            return {"success": False, "message": GENERIC_FAILURE}

        normalized_email = email.strip().lower()

        if not normalized_email or len(normalized_email) > 254:
            return {"success": False, "message": GENERIC_FAILURE}

        if not EMAIL_REGEX.fullmatch(normalized_email):
            return {"success": False, "message": GENERIC_FAILURE}

        if not password:
            return {"success": False, "message": GENERIC_FAILURE}

        password_bytes = password.encode("utf-8")

        if not 8 <= len(password_bytes) <= 72:
            return {"success": False, "message": GENERIC_FAILURE}

        if client_ip is not None:
            normalized_ip = client_ip.strip()

            if not normalized_ip:
                return {"success": False, "message": GENERIC_FAILURE}

        # Validate the stored bcrypt hash before checking it.
        if stored_hash is not None:
            if (
                len(stored_hash) != 60
                or not stored_hash.startswith(b"$2b$12$")
            ):
                return {"success": False, "message": GENERIC_FAILURE}

        now = time.monotonic()

        # Check limits and record the attempt atomically.
        with _rate_limit_lock:
            email_queue = _email_attempts[normalized_email]
            _remove_expired(email_queue, now)

            if normalized_ip is not None:
                ip_queue = _ip_attempts[normalized_ip]
                _remove_expired(ip_queue, now)

                if len(ip_queue) >= IP_FAILURE_LIMIT:
                    return {
                        "success": False,
                        "message": GENERIC_FAILURE,
                    }

            if len(email_queue) >= EMAIL_FAILURE_LIMIT:
                return {
                    "success": False,
                    "message": GENERIC_FAILURE,
                }

            _attempt_counter += 1
            attempt_id = _attempt_counter

            entry = (now, attempt_id)
            email_queue.append(entry)

            if normalized_ip is not None:
                _ip_attempts[normalized_ip].append(entry)

        # Important: bcrypt executes outside the lock because it is
        # computationally expensive.
        hash_to_check = (
            stored_hash if stored_hash is not None else _DUMMY_HASH
        )

        password_matches = bcrypt.checkpw(
            password_bytes,
            hash_to_check,
        )

        # A missing account always fails, even if the dummy password
        # happens to match.
        if stored_hash is None or not password_matches:
            return {"success": False, "message": GENERIC_FAILURE}

        # Clear email failures and remove this attempt from IP history.
        with _rate_limit_lock:
            _email_attempts.pop(normalized_email, None)

            if normalized_ip is not None:
                ip_queue = _ip_attempts.get(normalized_ip)

                if ip_queue is not None:
                    _ip_attempts[normalized_ip] = deque(
                        entry
                        for entry in ip_queue
                        if entry[1] != attempt_id
                    )

        return {
            "success": True,
            "message": "Login successful.",
        }

    except Exception:
        # Fail closed. Never expose internal exceptions or credentials.
        return {"success": False, "message": GENERIC_FAILURE}
