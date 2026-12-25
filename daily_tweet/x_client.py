"""Log in to X with OAuth 2.0 and post.

An X access token lasts two hours, so each run swaps the refresh token for a
new access token. X can return a new refresh token each time, which replaces
the old one. It has to be kept for the next run, so it is saved in token.enc,
encrypted with a key derived from the X client secret.
"""

import base64
import hashlib
import json
import os
from pathlib import Path

import requests
from cryptography.fernet import Fernet, InvalidToken

TOKEN_FILE = Path(__file__).parent / "token.enc"
TOKEN_URL = "https://api.x.com/2/oauth2/token"
POST_URL = "https://api.x.com/2/tweets"
X_KEYS = ("X_CLIENT_ID", "X_CLIENT_SECRET", "X_REFRESH_TOKEN")


class TweetError(Exception):
    """A failure to report without a traceback."""


def _cipher(client_secret):
    digest = hashlib.sha256(b"daily-tweet-token:" + client_secret.encode()).digest()
    return Fernet(base64.urlsafe_b64encode(digest))


def _load_refresh_token(client_secret, first_token):
    """Return the saved token, or first_token if that is newer or none is saved."""
    if not TOKEN_FILE.exists():
        return first_token
    try:
        saved = json.loads(_cipher(client_secret).decrypt(TOKEN_FILE.read_bytes().strip()))
    except InvalidToken:  # the client secret was changed
        return first_token
    # A different X_REFRESH_TOKEN means the user has logged in again.
    return saved["refresh_token"] if saved["first_token"] == first_token else first_token


def _save_refresh_token(client_secret, first_token, refresh_token):
    data = json.dumps({"first_token": first_token, "refresh_token": refresh_token})
    TOKEN_FILE.write_bytes(_cipher(client_secret).encrypt(data.encode()) + b"\n")


def log_in():
    """Return an access token that can post."""
    missing = [key for key in X_KEYS if not os.environ.get(key, "").strip()]
    if missing:
        raise TweetError(f"Missing X credentials: {', '.join(missing)}")
    client_id, client_secret, first_token = (os.environ[key].strip() for key in X_KEYS)

    response = requests.post(
        TOKEN_URL,
        auth=(client_id, client_secret),
        data={
            "grant_type": "refresh_token",
            "refresh_token": _load_refresh_token(client_secret, first_token),
            "client_id": client_id,
        },
        timeout=30,
    )
    if not response.ok:
        raise TweetError(
            f"X refused the login ({response.status_code}). Check X_CLIENT_ID and "
            "X_CLIENT_SECRET, then generate new OAuth 2.0 tokens and update "
            f"X_REFRESH_TOKEN.\n{response.text}"
        )
    tokens = response.json()
    # Save before anything else can fail: the old token may no longer work.
    if tokens.get("refresh_token"):
        _save_refresh_token(client_secret, first_token, tokens["refresh_token"])

    scopes = tokens.get("scope", "").split()
    if scopes and "tweet.write" not in scopes:
        raise TweetError(
            "The X token is not allowed to post: it lacks the tweet.write scope. "
            "Generate new OAuth 2.0 tokens that include tweet.write and update "
            f"X_REFRESH_TOKEN.\nScopes it has: {', '.join(scopes)}"
        )
    return tokens["access_token"]


def post_tweet(access_token, text):
    """Post once and return the ID. Never retried: a timed-out request may have posted."""
    response = requests.post(
        POST_URL,
        headers={"Authorization": f"Bearer {access_token}"},
        json={"text": text},
        timeout=30,
    )
    if not response.ok:
        hint = {
            402: " The X developer account may be out of credits.",
            403: " Check the app has Read and write permission and the token has tweet.write.",
        }.get(response.status_code, "")
        raise TweetError(f"X refused the tweet ({response.status_code}).{hint}\n{response.text}")
    return response.json()["data"]["id"]
