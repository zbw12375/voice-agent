# Voice Agent — Industrial Park Visitor Registration System

A voice AI system that receives phone calls and guides visitors through registration, replacing manual security guard workflows.

## Architecture

```
Phone Call (Visitor)
  └─> LiveKit Agent (SIP / Console)
        ├─> Collects: plate, company, phone, purpose
        ├─> Visitor Store (JSON file)
        └─> PushPlus Notification
              └─> Security Guard's WeChat
```

## Quick Start

### 1. Install dependencies

```bash
uv sync
```

### 2. Configure environment

Copy `.env.example` to `.env.local` and fill in your keys:

```bash
cp .env.example .env.local
```

Required variables:

| Variable | Description |
|----------|-------------|
| `LIVEKIT_URL` | LiveKit Cloud WebSocket URL |
| `LIVEKIT_API_KEY` | LiveKit API key |
| `LIVEKIT_API_SECRET` | LiveKit API secret |
| `PUSHPLUS_TOKEN` | PushPlus token for WeChat notifications |

### 3. Download models

```bash
uv run python src/visitor_agent.py download-files
```

### 4. Run locally (Console mode — no phone needed)

```bash
uv run python src/visitor_agent.py console
```

Speak into your microphone. The agent will greet you and collect visitor information through natural conversation.

### 5. Run with phone support

After configuring SIP trunking or LiveKit Phone Numbers:

```bash
uv run python src/visitor_agent.py dev
```

## Features

- **Natural conversation**: Short, human-like responses. Collects multiple fields in one turn when possible.
- **Return visitor detection**: Greets known visitors by name and recalls their previous visit details.
- **WeChat notifications**: Pushes complete visitor info to security staff via PushPlus.
- **Persistent records**: Visitor data stored in `visitor_records.json` for history lookup.

## Phone Integration (Optional)

### LiveKit Phone Numbers (Recommended)

```bash
lk number search --country-code CN --area-code XXX
lk number purchase --numbers +86XXXXXXXXXXX
lk sip dispatch create dispatch-rule.json
lk number update --id <ID> --sip-dispatch-rule-id <RULE_ID>
```

### Twilio SIP Trunk

Configure Twilio → LiveKit inbound trunk → dispatch rule pointing to `visitor-agent`.

## Tests

```bash
uv run pytest
```
