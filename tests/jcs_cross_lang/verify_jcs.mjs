#!/usr/bin/env node
// Cross-language RFC 8785 (JCS) + Ed25519 certificate verifier & re-serializer (Node.js).
// Zero external dependencies (Node.js stdlib `node:crypto` + `node:fs`).

import crypto from "node:crypto";
import fs from "node:fs";

const LIVE_ENVELOPE_FIELDS = new Set([
  "canonical_payload_sha256",
  "signature_algorithm",
  "signature_key_id",
  "signature_b64",
  "public_key_url",
  "signed_at_utc",
  "canonicalization_spec",
  "signed_message_format",
]);

function utf16Compare(a, b) {
  const len = Math.min(a.length, b.length);
  for (let i = 0; i < len; i++) {
    const diff = a.charCodeAt(i) - b.charCodeAt(i);
    if (diff !== 0) return diff;
  }
  return a.length - b.length;
}

function jcsSerialize(value) {
  if (value === null) return "null";
  if (typeof value === "boolean") return value ? "true" : "false";
  if (typeof value === "number") {
    if (!Number.isFinite(value)) throw new Error("Non-finite number in JCS");
    return Object.is(value, -0) ? "0" : JSON.stringify(value);
  }
  if (typeof value === "string") {
    return JSON.stringify(value);
  }
  if (Array.isArray(value)) {
    return "[" + value.map(jcsSerialize).join(",") + "]";
  }
  if (typeof value === "object") {
    const keys = Object.keys(value).sort(utf16Compare);
    return "{" + keys.map((k) => JSON.stringify(k) + ":" + jcsSerialize(value[k])).join(",") + "}";
  }
  throw new Error(`Unsupported type: ${typeof value}`);
}

const args = process.argv.slice(2);
let certPath = null;
let pubPath = null;
let outReserializedPath = null;
const pos = [];
for (let i = 0; i < args.length; i++) {
  if (args[i] === "--cert" && i + 1 < args.length) {
    certPath = args[++i];
  } else if ((args[i] === "--pubkey" || args[i] === "--pub") && i + 1 < args.length) {
    pubPath = args[++i];
  } else if (args[i] === "--out" && i + 1 < args.length) {
    outReserializedPath = args[++i];
  } else {
    pos.push(args[i]);
  }
}
certPath = certPath || pos[0];
pubPath = pubPath || pos[1];
outReserializedPath = outReserializedPath || pos[2];
if (!certPath || !pubPath) {
  console.error("Usage: node verify_jcs.mjs <cert.json> <pub.pem> [out_reserialized.json] (or --cert / --pubkey)");
  process.exit(2);
}

const raw = JSON.parse(fs.readFileSync(certPath, "utf8"));
const cert = raw.certificate && !raw.signature && !raw.canonical_payload_sha256 ? raw.certificate : raw;
const isLive = !cert.signature && (cert.signature_algorithm || cert.canonical_payload_sha256);

const body = {};
for (const [k, v] of Object.entries(cert)) {
  if (isLive ? !LIVE_ENVELOPE_FIELDS.has(k) : k !== "signature") {
    body[k] = v;
  }
}

const canonStr = jcsSerialize(body);
const digestHex = crypto.createHash("sha256").update(Buffer.from(canonStr, "utf8")).digest("hex");

const claimedSha = isLive ? cert.canonical_payload_sha256 : cert.signature.canonical_payload_sha256;
const sigB64 = isLive ? cert.signature_b64 : cert.signature.signature_b64;

if (digestHex !== claimedSha) {
  console.error(`NODE_JCS_SHA_MISMATCH: computed=${digestHex} claimed=${claimedSha}`);
  process.exit(1);
}

const msg = Buffer.from(`ALSI-CERT-ED25519-JCS-V2:${digestHex}`, "utf8");
const pubKey = crypto.createPublicKey(fs.readFileSync(pubPath, "utf8"));
const sigBytes = Buffer.from(sigB64, "base64");
const verified = crypto.verify(null, msg, pubKey, sigBytes);
if (!verified) {
  console.error("NODE_ED25519_VERIFY_FAILED");
  process.exit(1);
}

if (outReserializedPath) {
  // Deliberately scramble top-level key order and add pretty-print whitespace while preserving JSON semantics
  const scrambled = {};
  for (const k of Object.keys(cert).reverse()) {
    scrambled[k] = cert[k];
  }
  fs.writeFileSync(outReserializedPath, JSON.stringify(scrambled, null, 4) + "\n", "utf8");
}

console.log(JSON.stringify({ verified: true, runtime: "node", sha256: digestHex }));
