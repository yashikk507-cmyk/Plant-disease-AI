"""One-command launcher:  python run.py

Laptop par:  http://127.0.0.1:8000
Phone par (same Wi-Fi/hotspot): neeche diye gaye phone link kholo.
VPN wala IP (jaise 10.2.0.2) phone par nahi chalta, isliye saare
asli Wi-Fi/hotspot wale IP dikhaye jate hain.
"""
import ipaddress
import socket

import uvicorn


def phone_ips():
    """Saare private IPv4, sabse sahi pehle. VPN adapter sabse peeche."""
    found = set()
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            found.add(info[4][0])
    except Exception:
        pass
    # Default route wala IP bhi try karo (Wi-Fi/hotspot aksar yahi hota hai)
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        found.add(s.getsockname()[0])
        s.close()
    except Exception:
        pass

    def rank(ip):
        try:
            addr = ipaddress.ip_address(ip)
        except ValueError:
            return 99
        if addr.is_loopback or addr.is_link_local or not addr.is_private or ip.startswith(("198.18.", "198.19.")):
            return 99
        if ip.startswith("192.168."):
            return 0          # ghar ka Wi-Fi / Android hotspot
        if ip.startswith("172."):
            return 1          # iPhone hotspot (172.20.10.x) aadi
        if ip.startswith("10.2.0."):
            return 9          # VPN adapter - phone par nahi chalta
        return 2              # baaki 10.x network

    ips = sorted((ip for ip in found if rank(ip) < 99), key=rank)
    asli = [ip for ip in ips if rank(ip) < 9]
    return asli or ips


if __name__ == "__main__":
    print("=" * 56)
    print("  Laptop par kholo :  http://127.0.0.1:8000")
    ips = phone_ips()
    if ips:
        for ip in ips:
            print(f"  Phone par kholo  :  http://{ip}:8000   (same Wi-Fi/hotspot)")
    else:
        print("  Phone link: CMD mein ipconfig chalao, Wi-Fi ka IPv4 lo")
    print("  Band karne ke liye: Ctrl + C")
    print("=" * 56)
    uvicorn.run("backend.app.main:app", host="0.0.0.0", port=8000)
