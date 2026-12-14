# VidArrestNet Privacy and Data Protection Guide

## 1. Core Principles

VidArrestNet is designed with strict data minimization and local-only processing guardrails:

1. **Local-Only Processing**:
   - All AI inference, rule evaluation, and audio/video feature extraction run completely on the local Windows device.
   - Zero telemetry, zero audio streams, and zero conversational data are uploaded to cloud servers.

2. **Explicit User Authorization & Consent**:
   - VidArrestNet only captures media streams that the user explicitly authorizes.
   - Operating system permissions for screen and microphone capture are explicitly displayed in the UI.
   - The application does NOT secretly record background audio or inject into other processes.

3. **Event Logging Disabled By Default**:
   - Local SQLite logging of detection metadata is **disabled by default**.
   - The user must explicitly enable logging in `Settings & Privacy` for research purposes.
   - Even when enabled, raw audio and video files are NOT saved to disk. Only non-identifying metadata (timestamp, risk level, indicator categories, detector version, and execution duration) is retained.

4. **Automatic Redaction of PII & Credentials**:
   - Before any text snippet is written to the local SQLite database, the `redact_sensitive_text` utility automatically redacts:
     - 13-16 digit payment card numbers.
     - One-Time Passwords (OTPs), PINs, and UPI PINs.
     - Telephone and contact numbers.

5. **User Control & Deletion**:
   - Users can view all logged events in the `Recent Detection Event History` table.
   - A single-click "Clear Local Detection History" button permanently purges the local SQLite database.

6. **No Interception or Enforcement**:
   - VidArrestNet does not automatically hang up calls, block numbers, contact law enforcement, or intercept network packets.
   - The user remains in complete control at all times.
