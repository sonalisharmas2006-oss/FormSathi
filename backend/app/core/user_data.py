"""Supabase REST helpers using the user's JWT and RLS (never service-role credentials)."""

import logging
from urllib.parse import quote

import httpx
from fastapi import HTTPException

from app.config import settings
from app.core.auth import AuthenticatedUser


logger = logging.getLogger("formsathi.user_data")


def _headers(user: AuthenticatedUser):
    if not settings.supabase_url or not settings.supabase_anon_key:
        raise HTTPException(
            status_code=503,
            detail="Supabase is not configured on the API.",
        )
    return {
        "apikey": settings.supabase_anon_key,
        "Authorization": "Bearer " + user.access_token,
        "Content-Type": "application/json",
    }


def db_request(
    user: AuthenticatedUser,
    table: str,
    method: str = "GET",
    query: str = "",
    json_body=None,
):
    url = (
        settings.supabase_url.rstrip()
        + "/rest/v1/"
        + table
        + (("?" + query) if query else "")
    )
    try:
        with httpx.Client(timeout=20) as client:
            response = client.request(
                method, url, headers=_headers(user), json=json_body
            )
        if response.status_code == 404:
            return None
        if response.status_code >= 400:
            logger.error(
                "Supabase DB request failed: table=%s method=%s status=%s body=%s",
                table,
                method,
                response.status_code,
                response.text[:1000],
            )
            raise HTTPException(
                status_code=502,
                detail=(
                    f"Supabase database error ({response.status_code}): "
                    f"{response.text[:400]}"
                ),
            )
        return response.json() if response.content else None
    except httpx.HTTPError:
        raise HTTPException(
            status_code=503, detail="Supabase is temporarily unavailable."
        ) from None


def storage_upload(user: AuthenticatedUser, path: str, data: bytes, mime: str):
    safe_path = "/".join(quote(part, safe="") for part in path.split("/"))
    url = (
        settings.supabase_url.rstrip()
        + "/storage/v1/object/"
        + settings.supabase_bucket_name
        + "/"
        + safe_path
    )
    headers = _headers(user)
    headers["Content-Type"] = mime
    headers["x-upsert"] = "false"
    try:
        with httpx.Client(timeout=45) as client:
            response = client.post(url, headers=headers, content=data)
        if response.status_code >= 400:
            logger.error(
                "Supabase Storage upload failed: status=%s body=%s",
                response.status_code,
                response.text[:1000],
            )
            raise HTTPException(
                status_code=502,
                detail=(
                    f"Supabase Storage error ({response.status_code}): "
                    f"{response.text[:400]}"
                ),
            )
    except httpx.HTTPError:
        raise HTTPException(
            status_code=503, detail="Supabase Storage is temporarily unavailable."
        ) from None


def storage_delete(user: AuthenticatedUser, path: str):
    url = (
        settings.supabase_url.rstrip()
        + "/storage/v1/object/"
        + settings.supabase_bucket_name
    )
    try:
        with httpx.Client(timeout=20) as client:
            response = client.request(
                "DELETE", url, headers=_headers(user), json={"prefixes": [path]}
            )
        if response.status_code >= 400:
            logger.error(
                "Supabase Storage delete failed: status=%s body=%s",
                response.status_code,
                response.text[:1000],
            )
            raise HTTPException(
                status_code=502,
                detail="Could not delete document from private storage.",
            )
    except httpx.HTTPError:
        raise HTTPException(
            status_code=503, detail="Supabase Storage is temporarily unavailable."
        ) from None
