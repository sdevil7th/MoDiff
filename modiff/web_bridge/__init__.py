"""Fixed local resources for the optional MoDiff Web approval window."""

from pathlib import Path

from aiohttp import web


_HEADERS = {
    "Cache-Control": "no-store",
    "Content-Security-Policy": (
        "default-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'; "
        "script-src 'self'; style-src 'self'; connect-src 'self'"
    ),
    "Cross-Origin-Resource-Policy": "same-origin",
    "Referrer-Policy": "no-referrer",
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
}


def _asset(filename, content_type):
    path = Path(__file__).with_name(filename)

    async def serve(_request):
        return web.FileResponse(path, headers={**_HEADERS, "Content-Type": content_type})

    return serve


def register_web_bridge(app: web.Application):
    app.add_routes(
        [
            web.get("/web-bridge", _asset("index.html", "text/html; charset=utf-8")),
            web.get("/web-bridge.js", _asset("approval.js", "text/javascript; charset=utf-8")),
            web.get("/web-bridge.css", _asset("approval.css", "text/css; charset=utf-8")),
        ]
    )
