// Cross-language RFC 8785 (JCS) + Ed25519 certificate verifier & re-serializer (Go stdlib only).
package main

import (
	"bytes"
	"crypto/ed25519"
	"crypto/sha256"
	"crypto/x509"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"encoding/pem"
	"fmt"
	"math"
	"os"
	"sort"
	"strconv"
	"strings"
	"unicode/utf16"
)

var liveEnvelopeFields = map[string]bool{
	"canonical_payload_sha256": true,
	"signature_algorithm":      true,
	"signature_key_id":         true,
	"signature_b64":            true,
	"public_key_url":           true,
	"signed_at_utc":            true,
	"canonicalization_spec":    true,
	"signed_message_format":    true,
}

func formatES6Number(f float64) (string, error) {
	if math.IsNaN(f) || math.IsInf(f, 0) {
		return "", fmt.Errorf("non-finite number in JCS")
	}
	if f == 0 {
		return "0", nil
	}
	sign := ""
	if f < 0 {
		sign = "-"
		f = -f
	}
	raw := strconv.FormatFloat(f, 'e', -1, 64)
	parts := strings.Split(raw, "e")
	mant := parts[0]
	exp10, err := strconv.Atoi(parts[1])
	if err != nil {
		return "", err
	}
	digits := strings.ReplaceAll(mant, ".", "")
	digits = strings.TrimRight(digits, "0")
	n := exp10 + 1
	k := len(digits)

	var body string
	switch {
	case k <= n && n <= 21:
		body = digits + strings.Repeat("0", n-k)
	case 0 < n && n <= 21:
		body = digits[:n] + "." + digits[n:]
	case -6 < n && n <= 0:
		body = "0." + strings.Repeat("0", -n) + digits
	case k == 1:
		expOut := n - 1
		if expOut > 0 {
			body = fmt.Sprintf("%se+%d", digits, expOut)
		} else {
			body = fmt.Sprintf("%se-%d", digits, -expOut)
		}
	default:
		expOut := n - 1
		if expOut > 0 {
			body = fmt.Sprintf("%s.%se+%d", digits[:1], digits[1:], expOut)
		} else {
			body = fmt.Sprintf("%s.%se-%d", digits[:1], digits[1:], -expOut)
		}
	}
	return sign + body, nil
}

func serializeString(s string) string {
	var b strings.Builder
	b.WriteByte('"')
	for _, r := range s {
		switch r {
		case '\b':
			b.WriteString(`\b`)
		case '\t':
			b.WriteString(`\t`)
		case '\n':
			b.WriteString(`\n`)
		case '\f':
			b.WriteString(`\f`)
		case '\r':
			b.WriteString(`\r`)
		case '"':
			b.WriteString(`\"`)
		case '\\':
			b.WriteString(`\\`)
		default:
			if r < 0x20 {
				b.WriteString(fmt.Sprintf(`\u%04x`, r))
			} else {
				b.WriteRune(r)
			}
		}
	}
	b.WriteByte('"')
	return b.String()
}

func utf16Less(a, b string) bool {
	ua := utf16.Encode([]rune(a))
	ub := utf16.Encode([]rune(b))
	n := len(ua)
	if len(ub) < n {
		n = len(ub)
	}
	for i := 0; i < n; i++ {
		if ua[i] != ub[i] {
			return ua[i] < ub[i]
		}
	}
	return len(ua) < len(ub)
}

func jcsSerialize(v any) (string, error) {
	switch x := v.(type) {
	case nil:
		return "null", nil
	case bool:
		if x {
			return "true", nil
		}
		return "false", nil
	case float64:
		return formatES6Number(x)
	case string:
		return serializeString(x), nil
	case []any:
		var buf bytes.Buffer
		buf.WriteByte('[')
		for i, item := range x {
			if i > 0 {
				buf.WriteByte(',')
			}
			s, err := jcsSerialize(item)
			if err != nil {
				return "", err
			}
			buf.WriteString(s)
		}
		buf.WriteByte(']')
		return buf.String(), nil
	case map[string]any:
		keys := make([]string, 0, len(x))
		for k := range x {
			keys = append(keys, k)
		}
		sort.Slice(keys, func(i, j int) bool { return utf16Less(keys[i], keys[j]) })
		var buf bytes.Buffer
		buf.WriteByte('{')
		for i, k := range keys {
			if i > 0 {
				buf.WriteByte(',')
			}
			buf.WriteString(serializeString(k))
			buf.WriteByte(':')
			s, err := jcsSerialize(x[k])
			if err != nil {
				return "", err
			}
			buf.WriteString(s)
		}
		buf.WriteByte('}')
		return buf.String(), nil
	default:
		return "", fmt.Errorf("unsupported type %T", v)
	}
}

func main() {
	if len(os.Args) < 3 {
		fmt.Fprintln(os.Stderr, "Usage: go run verify_jcs.go <cert.json> <pub.pem> [out_reserialized.json]")
		os.Exit(2)
	}
	certBytes, err := os.ReadFile(os.Args[1])
	if err != nil {
		panic(err)
	}
	pubBytes, err := os.ReadFile(os.Args[2])
	if err != nil {
		panic(err)
	}

	var raw map[string]any
	if err := json.Unmarshal(certBytes, &raw); err != nil {
		panic(err)
	}
	cert := raw
	if inner, ok := raw["certificate"].(map[string]any); ok {
		if _, hasSig := raw["signature"]; !hasSig {
			if _, hasSha := raw["canonical_payload_sha256"]; !hasSha {
				cert = inner
			}
		}
	}

	_, hasNestedSig := cert["signature"]
	isLive := !hasNestedSig && (cert["signature_algorithm"] != nil || cert["canonical_payload_sha256"] != nil)

	body := make(map[string]any)
	for k, v := range cert {
		if isLive {
			if !liveEnvelopeFields[k] {
				body[k] = v
			}
		} else if k != "signature" {
			body[k] = v
		}
	}

	canon, err := jcsSerialize(body)
	if err != nil {
		panic(err)
	}
	sum := sha256.Sum256([]byte(canon))
	digestHex := hex.EncodeToString(sum[:])

	var claimedSha, sigB64 string
	if isLive {
		claimedSha, _ = cert["canonical_payload_sha256"].(string)
		sigB64, _ = cert["signature_b64"].(string)
	} else {
		sigMap := cert["signature"].(map[string]any)
		claimedSha, _ = sigMap["canonical_payload_sha256"].(string)
		sigB64, _ = sigMap["signature_b64"].(string)
	}

	if digestHex != claimedSha {
		fmt.Fprintf(os.Stderr, "GO_JCS_SHA_MISMATCH: computed=%s claimed=%s\n", digestHex, claimedSha)
		os.Exit(1)
	}

	block, _ := pem.Decode(pubBytes)
	if block == nil {
		panic("invalid PEM public key")
	}
	parsedKey, err := x509.ParsePKIXPublicKey(block.Bytes)
	if err != nil {
		panic(err)
	}
	edPub, ok := parsedKey.(ed25519.PublicKey)
	if !ok {
		panic("not an Ed25519 public key")
	}
	sigBytes, err := base64.StdEncoding.DecodeString(sigB64)
	if err != nil {
		panic(err)
	}
	msg := []byte("ALSI-CERT-ED25519-JCS-V2:" + digestHex)
	if !ed25519.Verify(edPub, msg, sigBytes) {
		fmt.Fprintln(os.Stderr, "GO_ED25519_VERIFY_FAILED")
		os.Exit(1)
	}

	if len(os.Args) >= 4 {
		// Re-serialize via Go encoding/json (normalizing numbers to JSON float64 and indenting)
		reOut, err := json.MarshalIndent(cert, "", "  ")
		if err != nil {
			panic(err)
		}
		if err := os.WriteFile(os.Args[3], append(reOut, '\n'), 0644); err != nil {
			panic(err)
		}
	}

	fmt.Printf("{\"verified\":true,\"runtime\":\"go\",\"sha256\":\"%s\"}\n", digestHex)
}
