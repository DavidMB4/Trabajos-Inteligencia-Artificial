"""Visor web local para revisar y descartar subcarpetas de videos en segundos."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
import os
import shutil
import urllib.parse
import webbrowser

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RAIZ_DISASTERVIEW = os.path.join(
    BASE_DIR, "datasets", "disasterview", "disasterview-raw", "images"
)
CARPETA_DESCARTADAS = os.path.join(BASE_DIR, "datasets", "_descartadas")
EXTENSIONES_IMG = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff")
MAX_THUMBS_POR_CARPETA = 4
PUERTO = 8765


def listar_clases_disponibles() -> list[str]:
    """Devuelve las carpetas de desastres existentes en disasterview."""
    if not os.path.isdir(RAIZ_DISASTERVIEW):
        return []
    return sorted(
        d
        for d in os.listdir(RAIZ_DISASTERVIEW)
        if os.path.isdir(os.path.join(RAIZ_DISASTERVIEW, d))
    )


def obtener_resumen_clase(clase: str) -> dict:
    """Lista subcarpetas de una clase con su conteo y hasta 4 imágenes de muestra."""
    ruta_clase = os.path.join(RAIZ_DISASTERVIEW, clase)
    if not os.path.isdir(ruta_clase):
        return {"clase": clase, "total_imagenes": 0, "carpetas": []}

    carpetas = []
    total_imagenes = 0
    for nombre in sorted(os.listdir(ruta_clase)):
        ruta_sub = os.path.join(ruta_clase, nombre)
        if not os.path.isdir(ruta_sub):
            continue
        imgs = sorted(
            f
            for f in os.listdir(ruta_sub)
            if os.path.isfile(os.path.join(ruta_sub, f))
            and f.lower().endswith(EXTENSIONES_IMG)
        )
        if not imgs:
            continue

        total_imagenes += len(imgs)
        if len(imgs) <= MAX_THUMBS_POR_CARPETA:
            muestras = imgs
        else:
            paso = (len(imgs) - 1) / (MAX_THUMBS_POR_CARPETA - 1)
            muestras = [imgs[round(i * paso)] for i in range(MAX_THUMBS_POR_CARPETA)]

        carpetas.append(
            {
                "nombre": nombre,
                "total": len(imgs),
                "muestras": muestras,
            }
        )

    return {
        "clase": clase,
        "total_imagenes": total_imagenes,
        "carpetas": carpetas,
    }


def resolver_ruta_segura(raiz: str, *partes: str) -> str | None:
    """Valida que la ruta resultante quede estrictamente dentro de raiz."""
    raiz_real = os.path.realpath(raiz)
    objetivo = os.path.realpath(os.path.join(raiz_real, *partes))
    if os.path.commonpath([raiz_real, objetivo]) != raiz_real:
        return None
    return objetivo


HTML_APP = """<!DOCTYPE html>
<html lang="es">
<head>
  <meta charset="utf-8" />
  <title>Revisión rápida de videos</title>
  <style>
    body { font-family: system-ui, sans-serif; background: #121417; color: #e9ecef; margin: 0; }
    header {
      position: sticky; top: 0; z-index: 10; background: #1c1f24;
      border-bottom: 1px solid #2f343c; padding: 12px 20px;
      display: flex; flex-wrap: wrap; gap: 14px; align-items: center; justify-content: space-between;
    }
    .stats { font-size: 15px; font-weight: 600; }
    .ok { color: #51cf66; }
    .low { color: #fcc419; }
    select, button {
      background: #2b3038; color: #fff; border: 1px solid #444b57;
      border-radius: 6px; padding: 7px 12px; font-size: 14px; cursor: pointer;
    }
    button:hover { background: #373d47; }
    .btn-del { background: #c92a2a; border-color: #e03131; }
    .btn-del:hover { background: #e03131; }
    .btn-undo { background: #1c7ed6; border-color: #228be6; }
    main { padding: 16px 20px; display: grid; grid-template-columns: repeat(auto-fill, minmax(460px, 1fr)); gap: 14px; }
    .card {
      background: #1c1f24; border: 1px solid #2f343c; border-radius: 10px;
      padding: 10px; display: flex; flex-direction: column; gap: 8px;
    }
    .card-head { display: flex; justify-content: space-between; align-items: center; gap: 8px; }
    .thumbs { display: grid; grid-template-columns: repeat(4, 1fr); gap: 6px; }
    .thumbs img { width: 100%; height: 110px; object-fit: cover; border-radius: 6px; background: #000; }
    .empty { padding: 40px; text-align: center; color: #adb5bd; grid-column: 1 / -1; }
  </style>
</head>
<body>
  <header>
    <div style="display:flex; gap:10px; align-items:center;">
      <label for="claseSel"><strong>Desastre:</strong></label>
      <select id="claseSel"></select>
      <button class="btn-undo" id="btnUndo" onclick="deshacer()" disabled>Deshacer último</button>
    </div>
    <div class="stats" id="stats">Cargando...</div>
  </header>
  <main id="grid"></main>

  <script>
    const clases = __CLASES_JSON__;
    let claseActual = __CLASE_INICIAL_JSON__;
    let totalActual = 0;
    let totalCarpetas = 0;
    const historialUndo = [];

    const sel = document.getElementById('claseSel');
    clases.forEach(c => {
      const opt = document.createElement('option');
      opt.value = c; opt.textContent = c;
      if (c === claseActual) opt.selected = true;
      sel.appendChild(opt);
    });
    sel.addEventListener('change', () => cargarClase(sel.value));

    function actualizarStats() {
      const el = document.getElementById('stats');
      const cls = totalActual >= 1500 ? 'ok' : 'low';
      el.innerHTML = `Subcarpetas: <b>${totalCarpetas}</b> &nbsp;|&nbsp; Imágenes restantes: <span class="${cls}">${totalActual}</span> (meta sugerida: 1500)`;
      document.getElementById('btnUndo').disabled = historialUndo.length === 0;
    }

    async function cargarClase(clase) {
      claseActual = clase;
      const res = await fetch('/api/clase?nombre=' + encodeURIComponent(clase));
      const data = await res.json();
      totalActual = data.total_imagenes;
      totalCarpetas = data.carpetas.length;
      actualizarStats();

      const grid = document.getElementById('grid');
      grid.innerHTML = '';
      if (data.carpetas.length === 0) {
        grid.innerHTML = '<div class="empty">No hay subcarpetas con imágenes en esta clase.</div>';
        return;
      }

      for (const carp of data.carpetas) {
        const card = document.createElement('div');
        card.className = 'card';
        card.id = 'card-' + carp.nombre;

        const imgsHtml = carp.muestras.map(m =>
          `<img loading="lazy" src="/img/${encodeURIComponent(clase)}/${encodeURIComponent(carp.nombre)}/${encodeURIComponent(m)}" alt="" />`
        ).join('');

        const title = document.createElement('div');
        const strong = document.createElement('strong');
        strong.textContent = carp.nombre;
        const countSpan = document.createElement('span');
        countSpan.style.color = '#adb5bd';
        countSpan.textContent = ` (${carp.total} fotos)`;
        title.appendChild(strong);
        title.appendChild(countSpan);

        const head = document.createElement('div');
        head.className = 'card-head';
        const btn = document.createElement('button');
        btn.className = 'btn-del';
        btn.textContent = 'Descartar carpeta';
        btn.onclick = () => descartar(clase, carp.nombre, carp.total, card);
        head.appendChild(title);
        head.appendChild(btn);

        const thumbs = document.createElement('div');
        thumbs.className = 'thumbs';
        thumbs.innerHTML = imgsHtml;

        card.appendChild(head);
        card.appendChild(thumbs);
        grid.appendChild(card);
      }
    }

    async function descartar(clase, subcarpeta, total, card) {
      const res = await fetch('/api/descartar', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({ clase, subcarpeta })
      });
      if (!res.ok) return;
      card.remove();
      totalActual -= total;
      totalCarpetas -= 1;
      historialUndo.push({ clase, subcarpeta });
      actualizarStats();
    }

    async function deshacer() {
      const ultimo = historialUndo.pop();
      if (!ultimo) return;
      const res = await fetch('/api/restaurar', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify(ultimo)
      });
      if (res.ok) {
        sel.value = ultimo.clase;
        await cargarClase(ultimo.clase);
      }
    }

    if (claseActual) cargarClase(claseActual);
  </script>
</body>
</html>
"""


class RevisorHandler(BaseHTTPRequestHandler):
    """Atiende la interfaz web, miniaturas y acciones de descarte/restauración."""

    def log_message(self, format: str, *args) -> None:
        return

    def _enviar_json(self, codigo: int, payload: dict) -> None:
        cuerpo = json.dumps(payload).encode("utf-8")
        self.send_response(codigo)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(cuerpo)))
        self.end_headers()
        self.wfile.write(cuerpo)

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/":
            clases = listar_clases_disponibles()
            inicial = clases[0] if clases else ""
            pagina = (
                HTML_APP.replace("__CLASES_JSON__", json.dumps(clases))
                .replace("__CLASE_INICIAL_JSON__", json.dumps(inicial))
                .encode("utf-8")
            )
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(pagina)))
            self.end_headers()
            self.wfile.write(pagina)
            return

        if parsed.path == "/api/clase":
            qs = urllib.parse.parse_qs(parsed.query)
            clase = qs.get("nombre", [""])[0]
            if not clase or not resolver_ruta_segura(RAIZ_DISASTERVIEW, clase):
                self._enviar_json(400, {"error": "Clase inválida"})
                return
            self._enviar_json(200, obtener_resumen_clase(clase))
            return

        if parsed.path.startswith("/img/"):
            partes = [urllib.parse.unquote(p) for p in parsed.path[5:].split("/")]
            if len(partes) != 3:
                self.send_error(404)
                return
            ruta_img = resolver_ruta_segura(RAIZ_DISASTERVIEW, *partes)
            if not ruta_img or not os.path.isfile(ruta_img):
                self.send_error(404)
                return
            mime, _ = mimetypes.guess_type(ruta_img)
            with open(ruta_img, "rb") as f:
                datos = f.read()
            self.send_response(200)
            self.send_header("Content-Type", mime or "image/jpeg")
            self.send_header("Content-Length", str(len(datos)))
            self.end_headers()
            self.wfile.write(datos)
            return

        self.send_error(404)

    def do_POST(self) -> None:
        largo = int(self.headers.get("Content-Length", "0"))
        try:
            datos = json.loads(self.rfile.read(largo).decode("utf-8"))
        except Exception:
            self._enviar_json(400, {"error": "JSON inválido"})
            return

        clase = datos.get("clase", "")
        subcarpeta = datos.get("subcarpeta", "")
        if not clase or not subcarpeta:
            self._enviar_json(400, {"error": "Faltan parámetros"})
            return

        if self.path == "/api/descartar":
            origen = resolver_ruta_segura(RAIZ_DISASTERVIEW, clase, subcarpeta)
            destino = resolver_ruta_segura(CARPETA_DESCARTADAS, clase, subcarpeta)
            if not origen or not destino or not os.path.isdir(origen):
                self._enviar_json(404, {"error": "Carpeta no encontrada"})
                return
            os.makedirs(os.path.dirname(destino), exist_ok=True)
            if os.path.exists(destino):
                shutil.rmtree(destino)
            shutil.move(origen, destino)
            print(f"[DESCARTADA] {clase}/{subcarpeta} -> datasets/_descartadas/{clase}/{subcarpeta}")
            self._enviar_json(200, {"ok": True})
            return

        if self.path == "/api/restaurar":
            origen = resolver_ruta_segura(CARPETA_DESCARTADAS, clase, subcarpeta)
            destino = resolver_ruta_segura(RAIZ_DISASTERVIEW, clase, subcarpeta)
            if not origen or not destino or not os.path.isdir(origen):
                self._enviar_json(404, {"error": "No se pudo restaurar"})
                return
            os.makedirs(os.path.dirname(destino), exist_ok=True)
            shutil.move(origen, destino)
            print(f"[RESTAURADA] {clase}/{subcarpeta}")
            self._enviar_json(200, {"ok": True})
            return

        self.send_error(404)


def main() -> None:
    clases = listar_clases_disponibles()
    if not clases:
        print(f"No se encontraron carpetas en: {RAIZ_DISASTERVIEW}")
        return

    servidor = ThreadingHTTPServer(("127.0.0.1", PUERTO), RevisorHandler)
    url = f"http://127.0.0.1:{PUERTO}/"
    print("=" * 60)
    print(f"Visor rápido listo en: {url}")
    print(f"Clases encontradas: {', '.join(clases)}")
    print("Las carpetas descartadas se mueven a datasets/_descartadas/")
    print("Presiona Ctrl+C en esta consola cuando termines.")
    print("=" * 60)
    webbrowser.open(url)
    try:
        servidor.serve_forever()
    except KeyboardInterrupt:
        print("\nCerrando visor...")
    finally:
        servidor.server_close()


if __name__ == "__main__":
    main()
