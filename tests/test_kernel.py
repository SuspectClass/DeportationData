"""The report kernel's network guard (template feature `kernel`).

Project-owned: the template tests it inside its runner tests (`test_kernel_rejects_external_network`),
which this project does not have yet.
"""

import pytest

from civic_notebook_tools.snapshot.kernel import local_address


@pytest.mark.parametrize("address", [("127.0.0.1", 5555), ("::1", 5555), ("localhost", 80), "/tmp/unix.sock"])
def test_loopback_and_unix_sockets_are_allowed(address):
    local_address(address)


@pytest.mark.parametrize("address", [("example.com", 443), ("93.184.216.34", 80), ("8.8.8.8", 53)])
def test_external_addresses_are_rejected(address):
    with pytest.raises(OSError, match="external network access is disabled"):
        local_address(address)
