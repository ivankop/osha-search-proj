import requests, pathlib
sections = ["1910.146","1910.147","1910.119","1910.1200","1910.1000","1910.132",
            "1910.134","1910.95","1910.106","1910.252","1926.501","1926.502",
            "1926.503","1926.650","1926.651","1926.652","1926.21"]
out = pathlib.Path("data/cfr"); out.mkdir(parents=True, exist_ok=True)
for s in sections:
    part = s.split(".")[0]
    url = f"https://www.ecfr.gov/api/versioner/v1/full/2026-11-01/title-29.xml?part={part}&section={s}"
    r = requests.get(url, timeout=60); r.raise_for_status()
    (out / f"{s}.xml").write_text(r.text, encoding="utf-8")
    print("saved", s)