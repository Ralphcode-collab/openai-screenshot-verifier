# openai-screenshot-verifier

Use GPT-4 Vision to extract structured data from payment screenshots and decide whether to auto-approve them. Built from a real flow that processes ~50 screenshots/day from Ukrainian banking apps (Monobank, PrivatBank, Sense, etc.).

## What it does

Given an image of a bank transfer screenshot, returns:

```json
{
  "amount_uah": 199,
  "recipient_card_last4": "9746",
  "transfer_time_iso": "2026-04-22T14:30:00+03:00",
  "bank_hint": "Monobank",
  "confidence": 0.94,
  "is_payment_screenshot": true,
  "warnings": []
}
```

Plus a `decide()` helper that turns this into `auto_approve | review | reject` based on:

- `confidence` ≥ threshold
- `amount_uah` matches expected
- `recipient_card_last4` matches your card
- timestamp is recent (within last 24h)
- no warnings (e.g. "image looks edited", "not a payment screenshot")

## Why not OCR?

Tesseract / EasyOCR will read pixels but not understand them. Real screenshots are messy:

- Numbers wrap across lines ("1\n99 ₴")
- Banks use different layouts every quarter
- Status badges look like amounts ("✅ 100%" vs "100 ₴")
- Some users send the wrong screen entirely (transaction list, not the receipt)

GPT-4 Vision handles all of this with one prompt and gives you typed JSON back via response_format.

## Quickstart

```bash
pip install -r requirements.txt
export OPENAI_API_KEY=sk-...
python -m verifier.cli examples/monobank_199_uah.jpg --expected-amount 199 --recipient-card-last4 9746
```

Output:

```
amount_uah: 199
recipient_card_last4: 9746
transfer_time_iso: 2026-04-22T14:30:00+03:00
bank_hint: Monobank
confidence: 0.94
decision: auto_approve
```

## Use as a library

```python
from verifier import ScreenshotVerifier, Decision

vrf = ScreenshotVerifier()  # picks up OPENAI_API_KEY
parsed = await vrf.parse_image(image_bytes=open("screen.jpg", "rb").read())

decision: Decision = vrf.decide(
    parsed,
    expected_amount_uah=199,
    expected_recipient_card_last4="9746",
)
if decision.action == "auto_approve":
    mark_paid(order_id)
elif decision.action == "review":
    queue_for_admin(order_id, reason=decision.reason)
else:
    notify_user_rejected(order_id, reason=decision.reason)
```

## Project layout

```
verifier/
├── __init__.py     Public API
├── client.py       OpenAI Vision call
├── parser.py       Pydantic model + decision logic
└── cli.py          Drop-in CLI
tests/
└── test_decision.py  Decision logic without hitting OpenAI
```

## Cost

GPT-4o-mini Vision: ~$0.0007 per screenshot at 1024×1024. With prompt caching enabled, batch processing drops further. Cheaper than human review at any scale > 5 screenshots/day.

## Caveats

- **Edited screenshots** (Photoshop, MoneyPad-style fakes) still fool the model some of the time. Always cross-check `transfer_time_iso` against your invoice creation time and reject anything older than 24h or in the future.
- **Privacy**: payment screenshots contain personal data. We send only the image bytes to OpenAI; we never store them long-term in our own logs. Configure your OpenAI account's data retention policy accordingly.
- **Production**: pair this with manual review queue for low-confidence cases. Don't auto-approve on confidence < 0.85.

## License

MIT.
