"""Tools: LinkedIn publish (sandbox and real API). Publisher prompt prepares post for API."""
from __future__ import annotations

from typing import Literal

from app.config import (
    LINKEDIN_ACCESS_TOKEN,
    LINKEDIN_PROFILE_ID,
    LINKEDIN_USE_SANDBOX,
    OPENAI_CHAT_MODEL,
)


def prepare_post_for_linkedin(post_text: str, chat_model: str | None = None) -> str:
    """Run Publisher prompt to prepare the approved post for the LinkedIn API. Returns final text."""
    from app.prompts import PUBLISHER_PROMPT
    from app.llm_utils import get_chat_llm

    model = chat_model or OPENAI_CHAT_MODEL
    chain = PUBLISHER_PROMPT | get_chat_llm(model, temperature=0)
    response = chain.invoke({"post": post_text})
    return (response.content or post_text).strip()


def publish_to_linkedin(
    post_text: str,
    mode: Literal["sandbox", "real"] | None = None,
    use_publisher_prep: bool = True,
    chat_model: str | None = None,
) -> dict:
    """
    Publish post to LinkedIn. Optionally runs Publisher prompt to prepare text first.
    In sandbox mode, simulates success; in real mode, uses LinkedIn API (organization share).
    """
    if use_publisher_prep:
        post_text = prepare_post_for_linkedin(post_text, chat_model=chat_model)
    use_sandbox = (mode or ("sandbox" if LINKEDIN_USE_SANDBOX else "real")) == "sandbox"

    if use_sandbox:
        return _publish_sandbox(post_text)
    return _publish_real(post_text)


def _publish_sandbox(post_text: str) -> dict:
    """Simulate LinkedIn publish: return success and saved payload."""
    payload = {
        "owner": "urn:li:organization:0",  # placeholder
        "text": {"text": post_text},
    }
    return {
        "success": True,
        "sandbox": True,
        "message": "Post published successfully (sandbox).",
        "payload": payload,
    }


def _publish_real(post_text: str) -> dict:
    """Call LinkedIn UGC API to create an organization post."""
    if not LINKEDIN_ACCESS_TOKEN or not LINKEDIN_PROFILE_ID:
        return {
            "success": False,
            "error": "LINKEDIN_ACCESS_TOKEN and LINKEDIN_ORG_ID must be set for real publish.",
        }
    import requests

    headers = {
        "Authorization": f"Bearer {LINKEDIN_ACCESS_TOKEN}",
        "Content-Type": "application/json",
        "X-Restli-Protocol-Version": "2.0.0",
        "LinkedIn-Version": "202601"
    }
    # Register upload (optional for text-only) then create post
    body = {
        "author": f"urn:li:person:{LINKEDIN_PROFILE_ID}",
        "lifecycleState": "PUBLISHED",
        "specificContent": {
            "com.linkedin.ugc.ShareContent": {
                "shareCommentary": {
                    "text": post_text
                },
                "shareMediaCategory": "NONE"
            }
        },
        "visibility": {
            "com.linkedin.ugc.MemberNetworkVisibility": "PUBLIC"
        }
    }
    resp = requests.post(
        "https://api.linkedin.com/v2/ugcPosts",
        headers=headers,
        json=body,
        timeout=30,
    )
    if resp.status_code in (200, 201):
        return {"success": True, "sandbox": False, "data": resp.json()}
    return {
        "success": False,
        "sandbox": False,
        "status_code": resp.status_code,
        "error": resp.text,
    }
