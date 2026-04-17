"""CLI: verify one screenshot from the command line."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from .client import ScreenshotVerifier


async def _run(args: argparse.Namespace) -> int:
    vrf = ScreenshotVerifier()
    parsed = await vrf.parse_image(image_path=args.image)

    print(parsed.model_dump_json(indent=2))

    if args.expected_amount is not None:
        decision = vrf.decide(
            parsed,
            expected_amount_uah=args.expected_amount,
            expected_recipient_card_last4=args.recipient_card_last4,
        )
        print(f"\ndecision: {decision.action}")
        print(f"reason:   {decision.reason}")
        return 0 if decision.action == "auto_approve" else 1
    return 0


def main() -> int:
    p = argparse.ArgumentParser(
        prog="verifier",
        description="Verify a payment screenshot via GPT-4 Vision",
    )
    p.add_argument("image", type=Path, help="Path to the screenshot image")
    p.add_argument(
        "--expected-amount",
        type=float,
        default=None,
        help="Expected transfer amount in UAH (enables decision logic)",
    )
    p.add_argument(
        "--recipient-card-last4",
        type=str,
        default=None,
        help="Last 4 digits of expected recipient card",
    )
    args = p.parse_args()
    if not args.image.exists():
        print(f"error: file not found: {args.image}", file=sys.stderr)
        return 2
    return asyncio.run(_run(args))


if __name__ == "__main__":
    raise SystemExit(main())
