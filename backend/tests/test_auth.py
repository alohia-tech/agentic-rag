import time

from fastapi.testclient import TestClient
from jose import jwt

from app.main import app

client = TestClient(app)
SECRET = "test-secret"


def make_token(secret=SECRET, exp_in=3600, aud="authenticated", sub="user-1"):
    return jwt.encode(
        {"sub": sub, "aud": aud, "exp": int(time.time()) + exp_in}, secret, algorithm="HS256"
    )


def get_me(token=None):
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    return client.get("/api/me", headers=headers)


def test_no_token():
    assert get_me().status_code == 401


def test_tampered_token():
    assert get_me(make_token(secret="wrong")).status_code == 401


def test_expired_token():
    assert get_me(make_token(exp_in=-10)).status_code == 401


def test_wrong_audience():
    assert get_me(make_token(aud="other")).status_code == 401


def test_valid_token():
    r = get_me(make_token())
    assert r.status_code == 200 and r.json() == {"id": "user-1"}


def test_es256_via_jwks(monkeypatch):
    """Tokens signed with an asymmetric key are verified against the JWKS."""
    from jose import jwk
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import ec

    from app import auth

    private = ec.generate_private_key(ec.SECP256R1())
    pem = private.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    )
    public_jwk = jwk.construct(private.public_key().public_bytes(
        serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo), "ES256").to_dict()
    public_jwk["kid"] = "k1"

    auth._jwks_cache.clear()
    monkeypatch.setattr(auth, "_refresh_jwks", lambda s: auth._jwks_cache.update({"k1": public_jwk}))

    def mint(kid):
        return jwt.encode(
            {"sub": "u-es", "aud": "authenticated", "exp": int(time.time()) + 600},
            pem.decode(), algorithm="ES256", headers={"kid": kid},
        )

    assert get_me(mint("k1")).json() == {"id": "u-es"}
    assert get_me(mint("unknown-kid")).status_code == 401
    auth._jwks_cache.clear()
