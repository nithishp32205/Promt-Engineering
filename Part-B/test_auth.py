import concurrent.futures
import threading
import concurrent.futures
import threading
import time
import bcrypt
import pytest

import auth

PASSWORD = "correct-password"
EMAIL = "user@example.com"


def make_hash(password):
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt(rounds=12))


HASH = make_hash(PASSWORD)


def login(email=EMAIL, password=PASSWORD, stored=HASH, ip=None):
    return auth.validate_login(email, password, stored, ip)


def assert_rejected(result):
    assert result["success"] is False
    assert result["message"] == auth.GENERIC_FAILURE


def clear_limits():
    with auth._rate_limit_lock:
        auth._email_attempts.clear()
        auth._ip_attempts.clear()


@pytest.fixture(autouse=True)
def reset_rate_limits():
    """Isolate rate-limit state between tests."""
    clear_limits()
    yield
    clear_limits()


def test_successful_login():
    result = login("User@example.com", ip="192.0.2.1")
    assert result["success"] is True
    assert result["message"] == "Login successful."


def test_wrong_password():
    assert_rejected(login(password="wrong-password"))


def test_missing_account():
    assert_rejected(login("missing@example.com", stored=None))


@pytest.mark.parametrize("email, password, stored", [
    ("", PASSWORD, HASH),
    ("invalid-email", PASSWORD, HASH),
    ("a" * 255 + "@example.com", PASSWORD, HASH),
    (EMAIL, "", HASH),
    (EMAIL, "short", HASH),
    (EMAIL, "x" * 73, HASH),
    (None, PASSWORD, HASH),
    (EMAIL, None, HASH),
    (EMAIL, PASSWORD, "invalid"),
])
def test_invalid_inputs(email, password, stored):
    assert_rejected(login(email, password, stored))


def test_malformed_hash():
    assert_rejected(login(stored=b"malformed-hash"))


def test_email_rate_limit():
    for _ in range(auth.EMAIL_FAILURE_LIMIT):
        assert_rejected(login(password="wrong-password"))
    assert_rejected(login())


def test_ip_rate_limit():
    for index in range(auth.IP_FAILURE_LIMIT):
        assert_rejected(login(f"user{index}@example.com",
                              "wrong-password", ip="192.0.2.10"))
    assert_rejected(login("another@example.com", ip="192.0.2.10"))


def test_success_clears_email_failures():
    for _ in range(3):
        login(password="wrong-password", ip="192.0.2.1")
    assert login(ip="192.0.2.1")["success"] is True
    with auth._rate_limit_lock:
        assert EMAIL not in auth._email_attempts


def test_parallel_attempts_respect_email_limit():
    barrier = threading.Barrier(10)

    def attempt(_):
        barrier.wait()
        return login(password="wrong-password")

    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as executor:
        results = list(executor.map(attempt, range(10)))

    assert all(result["success"] is False for result in results)
    with auth._rate_limit_lock:
        assert len(auth._email_attempts[EMAIL]) == auth.EMAIL_FAILURE_LIMIT


@pytest.mark.parametrize("email", [
    "USER@EXAMPLE.COM",
    "  user@example.com  ",
    "user+tag@example.com",
    "user@mail.example.co.in",
])
def test_valid_email_formats(email):
    assert login(email)["success"] is True


@pytest.mark.parametrize("email", [
    "userexample.com",
    "user@",
    "@example.com",
    "user@@example.com",
    "us er@example.com",
    "a" * 250 + "@example.com",
])
def test_bad_email_formats(email):
    assert_rejected(login(email))


@pytest.mark.parametrize("password", [
    "a" * 8, "a" * 72, "é" * 36, "pass word 123",
])
def test_allowed_passwords(password):
    assert login(password=password, stored=make_hash(password))["success"]


@pytest.mark.parametrize("password", ["a" * 7, "a" * 73, "é" * 37])
def test_password_length_rejected(password):
    # bcrypt can only hash up to 72 bytes
    stored = make_hash(password.encode("utf-8")[:72].decode("utf-8"))
    assert_rejected(login(password=password, stored=stored))


@pytest.mark.parametrize("email, password, stored", [
    (123, PASSWORD, HASH),
    (EMAIL, b"correct-password", HASH),
    (EMAIL, PASSWORD, 12345),
])
def test_wrong_types(email, password, stored):
    assert_rejected(login(email, password, stored))


def test_password_is_case_sensitive():
    assert_rejected(login(password=PASSWORD.upper()))


def test_email_case_cannot_bypass_limit():
    for _ in range(auth.EMAIL_FAILURE_LIMIT):
        login(password="wrong-password")
    assert_rejected(login(EMAIL.upper()))


def test_limit_does_not_block_other_users():
    for _ in range(auth.EMAIL_FAILURE_LIMIT + 1):
        login(password="wrong-password")
    assert login("other@example.com")["success"] is True

def test_crash_fails_closed(monkeypatch):
    def crash(*args):
        raise RuntimeError("simulated crash")

    monkeypatch.setattr(auth.bcrypt, "checkpw", crash)
    assert_rejected(login())


def test_missing_account_still_runs_bcrypt(monkeypatch):
    calls = []
    monkeypatch.setattr(auth.bcrypt, "checkpw",
                        lambda *args: calls.append(args) or False)
    assert_rejected(login(stored=None))
    assert len(calls) == 1


def test_blocked_user_skips_bcrypt(monkeypatch):
    for _ in range(auth.EMAIL_FAILURE_LIMIT):
        login(password="wrong-password")

    calls = []
    monkeypatch.setattr(auth.bcrypt, "checkpw",
                        lambda *args: calls.append(args) or True)
    assert_rejected(login())
    assert calls == []


def test_block_expires_after_window():
    for _ in range(auth.EMAIL_FAILURE_LIMIT):
        login(password="wrong-password")

    # Make the recorded attempts look older than 15 minutes
    with auth._rate_limit_lock:
        queue = auth._email_attempts[EMAIL]
        for i, (timestamp, attempt_id) in enumerate(queue):
            queue[i] = (timestamp - 901, attempt_id)

    assert login()["success"] is True


def test_password_not_leaked(caplog, capsys):
    caplog.set_level("DEBUG")
    login(password="SecretValue987")
    output = capsys.readouterr()
    assert "SecretValue987" not in caplog.text + output.out + output.err

def test_successes_do_not_count_against_ip():
    for _ in range(auth.IP_FAILURE_LIMIT + 1):
        assert login(ip="192.0.2.20")["success"] is True


def test_no_ip_means_no_ip_tracking():
    login(password="wrong-password")
    with auth._rate_limit_lock:
        assert not auth._ip_attempts


def test_dummy_hash_uses_12_rounds():
    assert auth._DUMMY_HASH.startswith(b"$2b$12$")

def test_last_attempt_before_email_limit():
    for _ in range(auth.EMAIL_FAILURE_LIMIT - 1):
        login(password="wrong-password")
    assert login()["success"] is True


def test_last_attempt_before_ip_limit():
    for i in range(auth.IP_FAILURE_LIMIT - 1):
        login(f"user{i}@example.com", "wrong-password", ip="192.0.2.30")
    assert login(ip="192.0.2.30")["success"] is True


def test_changing_ip_cannot_bypass_email_limit():
    for i in range(auth.EMAIL_FAILURE_LIMIT):
        login(password="wrong-password", ip=f"192.0.2.{i + 1}")
    assert_rejected(login(ip="192.0.2.99"))


def test_blocked_ip_does_not_block_other_ips():
    for i in range(auth.IP_FAILURE_LIMIT):
        login(f"user{i}@example.com", "wrong-password", ip="192.0.2.40")
    assert login(ip="192.0.2.41")["success"] is True


def test_ipv6_accepted():
    assert login(ip="2001:db8::1")["success"] is True


@pytest.mark.parametrize("ip", [123, b"192.0.2.1", ["192.0.2.1"]])
def test_wrong_ip_type(ip):
    assert_rejected(login(ip=ip))


@pytest.mark.parametrize("email", [
    "user@example.com\nBcc: other@example.com",
    "user\x00@example.com",
    "user@exa mple.com",
    "' OR '1'='1",
])
def test_suspicious_emails(email):
    assert_rejected(login(email))


def test_password_spaces_are_not_trimmed():
    assert_rejected(login(password=f" {PASSWORD} "))


@pytest.mark.parametrize("error", [ValueError, TypeError, MemoryError])
def test_bcrypt_errors_fail_closed(monkeypatch, error):
    def crash(*args):
        raise error("simulated")

    monkeypatch.setattr(auth.bcrypt, "checkpw", crash)
    assert_rejected(login())


def test_huge_email_rejected_quickly():
    start = time.perf_counter()
    assert_rejected(login("a" * 100_000 + "!"))
    assert time.perf_counter() - start < 1

