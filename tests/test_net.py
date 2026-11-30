"""lab.net verifies HTTPS servers against certifi's root certificates."""

import ssl

import certifi

from lab.net import ssl_context


def test_context_verifies_against_certifi():
    ctx = ssl_context()
    assert ctx.verify_mode == ssl.CERT_REQUIRED and ctx.check_hostname
    assert ctx.cert_store_stats()["x509_ca"] > 50
    assert certifi.where().endswith(".pem")
