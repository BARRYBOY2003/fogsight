"""Self-signed HTTPS certificate for the helmet gateway (the compass needs HTTPS).

    python tools/make_cert.py --ip 192.168.1.10      # the coordinator laptop's IP
    python -m fogsight.helmet_gateway --https          # then open https://192.168.1.10:8443

The phone shows a warning once ("connection not private"): tap Advanced -> Proceed.
No internet and no certificate authority are needed.
"""
from __future__ import annotations

import argparse
import datetime as dt
import ipaddress
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fogsight.common import ROOT  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ip", action="append", required=True, help="IP address(es) of the gateway laptop")
    ap.add_argument("--days", type=int, default=365)
    a = ap.parse_args()
    try:
        from cryptography import x509
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import ec
        from cryptography.x509.oid import NameOID
    except ImportError:
        raise SystemExit("pip install cryptography")

    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "FogSight helmet gateway")])
    san = [x509.IPAddress(ipaddress.ip_address(i)) for i in a.ip] + [x509.DNSName("localhost")]
    now = dt.datetime.now(dt.timezone.utc)
    cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name)
            .public_key(key.public_key()).serial_number(x509.random_serial_number())
            .not_valid_before(now - dt.timedelta(days=1)).not_valid_after(now + dt.timedelta(days=a.days))
            .add_extension(x509.SubjectAlternativeName(san), critical=False)
            .sign(key, hashes.SHA256()))
    out = ROOT / "config" / "certs"
    out.mkdir(parents=True, exist_ok=True)
    (out / "helmet.key").write_bytes(key.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
    (out / "helmet.crt").write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    print(f"saved {out / 'helmet.crt'} and helmet.key for {', '.join(a.ip)}")


if __name__ == "__main__":
    main()
