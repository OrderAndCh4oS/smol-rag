---
title: Billing API Integration Guide
description: End-to-end guide for authenticating, creating invoices safely with idempotency, and handling HTTP 429 rate-limit retries.
---

# Billing API Integration Guide

This guide walks through reliable production integration with the Acme Billing API, focusing on `POST /v2/invoices` (`createInvoice`) and safe retry semantics.

## Authentication & Idempotency Preconditions

Before calling `POST /v2/invoices`, ensure your client sets **both** headers:

1. `Authorization: Bearer <token>` using a JWT minted for `BearerAuth`.
2. `Idempotency-Key: <uuid4>` — **required on every write call**. Reuse the exact same key across retries for up to 24 hours; never generate a fresh UUID when retrying a `429` or network timeout, or you risk creating duplicate invoices.

> **Warning:** Reusing an `Idempotency-Key` with a different `CreateInvoiceRequest` payload returns HTTP `400` (`idempotency_payload_mismatch`).

## Python Client with Safe 429 Retries

The following `BillingClient` demonstrates how to call `POST /v2/invoices` and `GET /v2/invoices/{invoice_id}` while respecting `Retry-After` headers and preserving `Idempotency-Key` across attempts:

```python
import asyncio
import uuid
from dataclasses import dataclass
from typing import Any

import httpx


@dataclass
class RetryConfig:
    max_attempts: int = 4
    base_backoff_seconds: float = 0.5
    max_backoff_seconds: float = 8.0


class BillingClient:
    """Async client for Acme Billing API with idempotent 429 retry handling."""

    def __init__(
        self,
        api_token: str,
        base_url: str = "https://api.acme-billing.example/v2",
        retry_config: RetryConfig | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.retry_config = retry_config or RetryConfig()
        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            headers={
                "Authorization": f"Bearer {api_token}",
                "Content-Type": "application/json",
            },
            timeout=30.0,
        )

    async def create_invoice(
        self,
        customer_id: str,
        currency: str,
        items: list[dict[str, Any]],
        *,
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        """Call POST /v2/invoices safely, retrying 429/5xx with the same Idempotency-Key."""
        key = idempotency_key or str(uuid.uuid4())
        payload = {
            "customer_id": customer_id,
            "currency": currency,
            "items": items,
        }

        for attempt in range(1, self.retry_config.max_attempts + 1):
            response = await self._client.post(
                "/v2/invoices",
                headers={"Idempotency-Key": key},
                json=payload,
            )
            if response.status_code == 201:
                return response.json()

            if response.status_code == 429 and attempt < self.retry_config.max_attempts:
                retry_after = response.headers.get("Retry-After")
                delay = (
                    float(retry_after)
                    if retry_after and retry_after.isdigit()
                    else min(
                        self.retry_config.base_backoff_seconds * (2 ** (attempt - 1)),
                        self.retry_config.max_backoff_seconds,
                    )
                )
                await asyncio.sleep(delay)
                continue

            if response.status_code >= 500 and attempt < self.retry_config.max_attempts:
                await asyncio.sleep(self.retry_config.base_backoff_seconds * (2 ** (attempt - 1)))
                continue

            response.raise_for_status()

        raise RuntimeError("Exceeded maximum retry attempts for createInvoice")

    async def get_invoice(self, invoice_id: str) -> dict[str, Any]:
        """Fetch an existing Invoice via GET /v2/invoices/{invoice_id}."""
        response = await self._client.get(f"/v2/invoices/{invoice_id}")
        response.raise_for_status()
        return response.json()

    async def aclose(self) -> None:
        await self._client.aclose()
```

Note that `RateLimitError` responses include both the standard `ErrorResponse` fields (`code`, `message`, `request_id`) and `retry_after_seconds` in the JSON body in addition to the HTTP `Retry-After` header.
