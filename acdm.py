#!/usr/bin/env python3
"""
ACDM - Anular Code with Data Modulation
Versión robusta: sectores rellenos (pieslice), sincronización coarse-to-fine,
umbral adaptativo, compresión zlib y CRC16. Una sola app Flask.
"""

import math
import io
import base64
import struct
import zlib
from flask import Flask, render_template_string, request, jsonify
from PIL import Image, ImageDraw
import numpy as np

app = Flask(__name__)

# ============================================================
# PARÁMETROS FÍSICOS DEL CÓDIGO
# ============================================================
R0 = 38                    # Radio central del anillo 0 (sincronización)
W = 14                     # Ancho de cada anillo (grosor del anillo)
NUM_SECTORS = 16           # Sectores por anillo (22.5° cada uno)
SYNC_PATTERN = [1] * 8 + [0] * 8   # 8 negros + 8 blancos
COMPRESSION_THRESHOLD = 100
MAX_DECODE_SIDE = 5000   # Códigos largos pueden superar 4000 px
SYNC_PROBE_SIDE = 800    # Toda la búsqueda de sync se hace a esta resolución
MIN_SYNC_MATCHES = 15      # Mínimo de sectores correctos en anillo 0
MAX_TEXT_LEN = 5000        # Límite razonable de entrada

# Búsqueda de centro (coarse-to-fine)
COARSE_RANGE = 20
COARSE_STEP = 4
FINE_RANGE = 3
FINE_STEP = 1
RADIUS_SEARCH = 8          # ± px al evaluar sync (refinado después)
# Muestreo vectorizado: 3×3 puntos por sector (suficiente y ~10× más rápido)
_SAMP_RF = np.array([0.25, 0.55, 0.85], dtype=np.float32)
_SAMP_AF = np.array([0.18, 0.50, 0.82], dtype=np.float32)
_SAMP_PER_SECTOR = len(_SAMP_RF) * len(_SAMP_AF)
_REL_R = np.tile(_SAMP_RF, len(_SAMP_AF))
_REL_A = np.repeat(_SAMP_AF, len(_SAMP_RF))
_SYNC_ARR = np.array(SYNC_PATTERN, dtype=np.int8)
_SECTOR_SPAN = 2.0 * math.pi / NUM_SECTORS

CRC16_TABLE = None


def crc16(data: bytes) -> int:
    """CRC-16-CCITT (polinomio 0x1021, init 0xFFFF)."""
    global CRC16_TABLE
    if CRC16_TABLE is None:
        poly = 0x1021
        table = []
        for i in range(256):
            crc = i << 8
            for _ in range(8):
                crc = ((crc << 1) ^ poly) if (crc & 0x8000) else (crc << 1)
                crc &= 0xFFFF
            table.append(crc)
        CRC16_TABLE = table
    crc = 0xFFFF
    for b in data:
        crc = (crc << 8) ^ CRC16_TABLE[((crc >> 8) ^ b) & 0xFF]
        crc &= 0xFFFF
    return crc


def bytes_to_bits(data: bytes) -> list:
    """MSB primero, 8 bits por byte."""
    bits = []
    for b in data:
        for i in range(7, -1, -1):
            bits.append((b >> i) & 1)
    return bits


def bits_to_bytes(bits: list) -> bytearray:
    out = bytearray()
    for i in range(0, len(bits) - 7, 8):
        val = 0
        for j in range(8):
            val = (val << 1) | bits[i + j]
        out.append(val)
    return out


def build_payload(text: str) -> bytes:
    """
    Codificación: [len LE 2][flags+data][crc LE 2]
    flags 0x01 = datos comprimidos con zlib.
    """
    raw = text.encode('utf-8')
    if len(raw) > COMPRESSION_THRESHOLD:
        body = zlib.compress(raw, level=9)
        flags = 0x01
    else:
        body = raw
        flags = 0x00
    payload = bytes([flags]) + body
    packet = struct.pack('<H', len(payload)) + payload + struct.pack('<H', crc16(payload))
    return packet


# ============================================================
# GENERADOR – sectores pieslice en anillos concéntricos
# ============================================================
class ACDMGenerator:
    @staticmethod
    def draw_annulus_sector(draw, cx, cy, r_center, sector_idx, fill, width=W):
        """Dibuja un sector de anillo: pieslice exterior + hueco interior."""
        r_out = r_center + width / 2
        r_in = max(0.0, r_center - width / 2)
        start = sector_idx * 360.0 / NUM_SECTORS
        end = (sector_idx + 1) * 360.0 / NUM_SECTORS
        bbox_o = [cx - r_out, cy - r_out, cx + r_out, cy + r_out]
        draw.pieslice(bbox_o, start, end, fill=fill, outline='black')
        if r_in > 0.5:
            bbox_i = [cx - r_in, cy - r_in, cx + r_in, cy + r_in]
            draw.pieslice(bbox_i, start, end, fill='white', outline='black')

    @staticmethod
    def ring_center_radius(ring_index: int) -> float:
        """Anillo k: radio central R0 + k*W (k=0 sync, k=1 ref negra)."""
        return R0 + ring_index * W

    @staticmethod
    def generate_image(text: str) -> Image.Image:
        if len(text) > MAX_TEXT_LEN:
            raise ValueError(f"Texto demasiado largo (máx. {MAX_TEXT_LEN} caracteres)")

        packet = build_payload(text)
        bits = bytes_to_bits(packet)
        data_rings = max(1, (len(bits) + NUM_SECTORS - 1) // NUM_SECTORS)
        total_rings = 2 + data_rings  # sync + ref + datos
        outer_r = R0 + (total_rings + 2) * W
        image_size = max(600, int(outer_r * 2 + 100))
        img = Image.new('RGB', (image_size, image_size), 'white')
        draw = ImageDraw.Draw(img)
        cx = cy = image_size // 2

        # Anillos de datos: de fuera hacia dentro (el hueco blanco no borra anillos interiores)
        for ring_k in range(2 + data_rings - 1, 1, -1):
            r_c = ACDMGenerator.ring_center_radius(ring_k)
            ring_data_idx = ring_k - 2
            for s in range(NUM_SECTORS):
                idx = ring_data_idx * NUM_SECTORS + s
                if idx < len(bits) and bits[idx] == 1:
                    ACDMGenerator.draw_annulus_sector(draw, cx, cy, r_c, s, 'black')

        # Anillo 1: anillo negro completo (360°)
        r1 = ACDMGenerator.ring_center_radius(1)
        r1_out, r1_in = r1 + W / 2, r1 - W / 2
        draw.ellipse([cx - r1_out, cy - r1_out, cx + r1_out, cy + r1_out], fill='black')
        draw.ellipse([cx - r1_in, cy - r1_in, cx + r1_in, cy + r1_in], fill='white')

        # Anillo 0 encima: patrón de sincronización (no queda tapado por el anillo 1)
        for s in range(NUM_SECTORS):
            color = 'black' if SYNC_PATTERN[s] == 1 else 'white'
            ACDMGenerator.draw_annulus_sector(
                draw, cx, cy, ACDMGenerator.ring_center_radius(0), s, color
            )

        return img


# ============================================================
# LECTOR – muestreo NumPy vectorizado, sync en imagen reducida
# ============================================================
class ACDMReader:
    @staticmethod
    def to_gray_array(img: Image.Image) -> np.ndarray:
        if img.mode != 'RGB':
            img = img.convert('RGB')
        arr = np.asarray(img, dtype=np.float32)
        return 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]

    @staticmethod
    def prepare_image(img: Image.Image) -> tuple:
        if img.mode != 'RGB':
            img = img.convert('RGB')
        w, h = img.size
        max_side = max(w, h)
        scale = 1.0
        if max_side > MAX_DECODE_SIDE:
            scale = MAX_DECODE_SIDE / max_side
            img = img.resize(
                (int(w * scale), int(h * scale)), Image.Resampling.LANCZOS
            )
        elif max_side < 500:
            scale = 500 / max_side
            img = img.resize(
                (int(w * scale), int(h * scale)), Image.Resampling.LANCZOS
            )
        return img, ACDMReader.to_gray_array(img), scale

    @staticmethod
    def _downscale_gray(gray: np.ndarray, target_side: int) -> tuple:
        h, w = gray.shape
        side = max(h, w)
        if side <= target_side:
            return gray, 1.0
        factor = target_side / side
        probe = Image.fromarray(gray.astype(np.uint8)).resize(
            (int(w * factor), int(h * factor)), Image.Resampling.BILINEAR
        )
        return np.asarray(probe, dtype=np.float32), factor

    @staticmethod
    def sample_ring(gray: np.ndarray, cx: float, cy: float,
                    r_center: float, ring_w: float) -> np.ndarray:
        """Mediana por sector (16,) en una sola pasada vectorizada."""
        h, w = gray.shape
        r_in = r_center - ring_w * 0.5 + 1.0
        dr = max(1.0, ring_w - 2.0)
        s_ids = np.repeat(np.arange(NUM_SECTORS), _SAMP_PER_SECTOR)
        radii = r_in + np.tile(_REL_R, NUM_SECTORS) * dr
        ang = s_ids * _SECTOR_SPAN + np.tile(_REL_A, NUM_SECTORS) * _SECTOR_SPAN
        xs = np.clip(np.round(cx + radii * np.cos(ang)).astype(np.int32), 0, w - 1)
        ys = np.clip(np.round(cy + radii * np.sin(ang)).astype(np.int32), 0, h - 1)
        return np.median(gray[ys, xs].reshape(NUM_SECTORS, _SAMP_PER_SECTOR), axis=1)

    @staticmethod
    def _ring_bits(intensities: np.ndarray, thr: float = None) -> np.ndarray:
        if thr is None:
            thr = (float(intensities.min()) + float(intensities.max())) / 2.0
        return (intensities < thr + 0.5).astype(np.int8)

    @staticmethod
    def _sync_score(bits: np.ndarray) -> tuple:
        best_m, best_rot = 0, 0
        for rot in range(NUM_SECTORS):
            m = int(np.sum(bits == np.roll(_SYNC_ARR, rot)))
            if m > best_m:
                best_m, best_rot = m, rot
        return best_m, best_rot

    @staticmethod
    def _ref_ring_hits(gray, cx, cy, sync_r, ring_w, thr=None) -> int:
        ints = ACDMReader.sample_ring(gray, cx, cy, sync_r + ring_w, ring_w)
        bits = ACDMReader._ring_bits(ints, thr)
        return int(np.sum(bits))

    @staticmethod
    def evaluate_center(gray, cx: int, cy: int, cx0: int, cy0: int,
                        r0: float) -> tuple:
        w_eff = max(3.0, W * r0 / R0)
        r0_i = int(round(r0))
        rad_rng = max(RADIUS_SEARCH, int(w_eff * 0.6))
        best_score, best_r, best_rot, best_m = -1e9, r0_i, 0, 0
        r_lo, r_hi = r0_i - rad_rng, r0_i + rad_rng
        dist_pen = ((cx - cx0) ** 2 + (cy - cy0) ** 2) * 0.05
        for r in range(r_lo, r_hi + 1, 2):
            if r < w_eff * 0.4:
                continue
            m, rot = ACDMReader._sync_score(
                ACDMReader._ring_bits(ACDMReader.sample_ring(gray, cx, cy, r, w_eff))
            )
            score = m * 1000 - abs(r - r0) * 5 - dist_pen
            if score > best_score:
                best_score, best_r, best_rot, best_m = score, r, rot, m
        for r in range(max(r_lo, best_r - 1), min(r_hi, best_r + 1) + 1):
            if r < w_eff * 0.4:
                continue
            m, rot = ACDMReader._sync_score(
                ACDMReader._ring_bits(ACDMReader.sample_ring(gray, cx, cy, r, w_eff))
            )
            score = m * 1000 - abs(r - r0) * 5 - dist_pen
            if score > best_score:
                best_score, best_r, best_rot, best_m = score, r, rot, m
        return best_r, best_rot, best_m

    @staticmethod
    def _validate_sync(gray, cx, cy, cx0, cy0, r0, ring_w) -> tuple:
        sync_r, rot, matches = ACDMReader.evaluate_center(gray, cx, cy, cx0, cy0, r0)
        if matches < MIN_SYNC_MATCHES - 1:
            return None
        if ACDMReader._ref_ring_hits(gray, cx, cy, sync_r, ring_w) < NUM_SECTORS - 1:
            return None
        return sync_r, rot, matches

    @staticmethod
    def find_center_and_sync(gray, scale: float = 1.0) -> tuple:
        """
        1) Vía rápida: centro geométrico (códigos bien encuadrados).
        2) Sync en imagen ~800 px (barato) → mapeo a resolución completa.
        3) Refinado fino ±3 px solo en el candidato ganador.
        """
        h, w = gray.shape
        cx0, cy0 = w // 2, h // 2
        r0, ring_w = R0 * scale, W * scale

        hit = ACDMReader._validate_sync(gray, cx0, cy0, cx0, cy0, r0, ring_w)
        if hit:
            sync_r, rot, matches = hit
            print(f"Centro encontrado: ({cx0}, {cy0}) [rápido]")
            print(f"Radio sync: {sync_r}, rotación: {rot}, aciertos: {matches}/{NUM_SECTORS}")
            return cx0, cy0, sync_r, rot, matches

        probe, pf = ACDMReader._downscale_gray(gray, SYNC_PROBE_SIDE)
        ph, pw = probe.shape
        pcx0, pcy0 = pw // 2, ph // 2
        pr0, pw_eff = r0 * pf, ring_w * pf
        best = None

        def scan(probe_g, base_x, base_y, rng, step):
            nonlocal best
            for dx in range(-rng, rng + 1, step):
                for dy in range(-rng, rng + 1, step):
                    cx, cy = base_x + dx, base_y + dy
                    if cx < 12 or cy < 12 or cx >= pw - 12 or cy >= ph - 12:
                        continue
                    sync_r, rot, m = ACDMReader.evaluate_center(
                        probe_g, cx, cy, pcx0, pcy0, pr0
                    )
                    if m < MIN_SYNC_MATCHES - 1:
                        continue
                    rank = (m, -((cx - pcx0) ** 2 + (cy - pcy0) ** 2))
                    if best is None or rank > best[0]:
                        best = (rank, cx, cy, sync_r, rot, m)

        scan(probe, pcx0, pcy0, COARSE_RANGE, COARSE_STEP)
        if best is None:
            raise ValueError(f"Sync failed (0/{NUM_SECTORS})")
        _, bx, by, _, _, _ = best
        scan(probe, bx, by, FINE_RANGE, FINE_STEP)

        _, px, py, psync, prot, pmatch = best
        cx_f = int(round(px / pf))
        cy_f = int(round(py / pf))
        sync_f = psync / pf

        hit = ACDMReader._validate_sync(gray, cx_f, cy_f, cx0, cy0, r0, ring_w)
        if hit is None:
            for dx in range(-FINE_RANGE, FINE_RANGE + 1):
                for dy in range(-FINE_RANGE, FINE_RANGE + 1):
                    if dx == 0 and dy == 0:
                        continue
                    hit = ACDMReader._validate_sync(
                        gray, cx_f + dx, cy_f + dy, cx0, cy0, r0, ring_w
                    )
                    if hit:
                        cx_f += dx
                        cy_f += dy
                        break
                if hit:
                    break

        if hit is None:
            ref_h = ACDMReader._ref_ring_hits(gray, cx_f, cy_f, sync_f, ring_w)
            raise ValueError(f"Sync failed (ref {ref_h}/{NUM_SECTORS})")

        sync_r, rotation, best_score = hit
        print(f"Centro encontrado: ({cx_f}, {cy_f})")
        print(
            f"Radio sync: {sync_r}, rotación: {rotation}, "
            f"aciertos: {best_score}/{NUM_SECTORS}"
        )
        if best_score < MIN_SYNC_MATCHES:
            raise ValueError(f"Sync failed ({best_score}/{NUM_SECTORS})")
        return cx_f, cy_f, sync_r, rotation, best_score

    @staticmethod
    def calibrate_levels(gray, cx, cy, sync_radius, ring_w: float) -> tuple:
        ref_ints = ACDMReader.sample_ring(gray, cx, cy, sync_radius + ring_w, ring_w)
        black_level = float(np.median(ref_ints))
        max_r = min(cx, cy, gray.shape[1] - cx, gray.shape[0] - cy) - 10
        rad = min(sync_radius + 10 * ring_w + 30, max_r)
        white_samples = []
        if rad > sync_radius + 3 * ring_w:
            for deg in range(0, 360, 45):
                ang = math.radians(deg)
                x = int(cx + rad * math.cos(ang))
                y = int(cy + rad * math.sin(ang))
                if 0 <= x < gray.shape[1] and 0 <= y < gray.shape[0]:
                    white_samples.append(gray[y, x])
        white_level = float(np.median(white_samples)) if white_samples else 240.0
        if white_level <= black_level + 10:
            white_level = black_level + 80.0
        print(f"Niveles: negro={black_level:.0f}, blanco={white_level:.0f}")
        return black_level, white_level

    @staticmethod
    def read_ring_bits(gray, cx, cy, r_center, black_level, white_level,
                       ring_w: float = W) -> list:
        thr = (black_level + white_level) / 2.0
        ints = ACDMReader.sample_ring(gray, cx, cy, r_center, ring_w)
        return ACDMReader._ring_bits(ints, thr).tolist()

    @staticmethod
    def align_bits(bits: list, rotation: int) -> list:
        return [bits[(i + rotation) % NUM_SECTORS] for i in range(NUM_SECTORS)]

    @staticmethod
    def decode_image(image: Image.Image) -> str:
        img, gray, scale = ACDMReader.prepare_image(image)
        ring_w = W * scale

        try:
            cx, cy, sync_r, rotation, _ = ACDMReader.find_center_and_sync(gray, scale)
        except ValueError as e:
            print(str(e))
            return str(e)

        black_level, white_level = ACDMReader.calibrate_levels(
            gray, cx, cy, sync_r, ring_w
        )
        ring_step = ring_w
        thr = (black_level + white_level) / 2.0

        max_radius = min(cx, cy, gray.shape[1] - cx, gray.shape[0] - cy) - 15
        all_bits = []
        ring_k = 2
        data_len = None
        bits_needed = None

        while True:
            r_center = sync_r + ring_k * ring_step
            if r_center + ring_w / 2 > max_radius:
                break
            ints = ACDMReader.sample_ring(gray, cx, cy, r_center, ring_w)
            raw_bits = ACDMReader._ring_bits(ints, thr).tolist()
            all_bits.extend(ACDMReader.align_bits(raw_bits, rotation))

            if data_len is None and len(all_bits) >= 32:
                header = bits_to_bytes(all_bits[:32])
                if len(header) >= 2:
                    data_len = struct.unpack('<H', bytes(header[:2]))[0]
                    if data_len > 50000:
                        return f"Longitud de datos inválida ({data_len})"
                    bits_needed = (2 + data_len + 2) * 8

            if bits_needed is not None and len(all_bits) >= bits_needed:
                break

            ring_k += 1
            if ring_k > 500:
                break

        print(f"Anillos leídos: {ring_k - 1}, bits totales: {len(all_bits)}")

        if data_len is None:
            return "Datos insuficientes (cabecera incompleta)"

        byte_data = bits_to_bytes(all_bits)
        print(f"Longitud declarada: {data_len}, bytes disponibles: {len(byte_data)}")

        if len(byte_data) < 4 + data_len:
            return (
                f"Longitud de datos inválida "
                f"(declarada {data_len}, disponible {max(0, len(byte_data) - 4)})"
            )

        payload = bytes(byte_data[2:2 + data_len])
        stored_crc = struct.unpack('<H', bytes(byte_data[2 + data_len:4 + data_len]))[0]
        if crc16(payload) != stored_crc:
            print("Error de CRC")
            return "Error de CRC"

        flags = payload[0]
        body = payload[1:]
        if flags & 0x01:
            try:
                body = zlib.decompress(body)
            except zlib.error as e:
                return f"Error descompresión: {e}"

        try:
            text = body.decode('utf-8')
        except UnicodeDecodeError:
            return "Error UTF-8"

        print(f"Texto decodificado: {text}")
        return text


# ============================================================
# PRUEBAS AUTOMÁTICAS (opcional al ejecutar con --test)
# ============================================================
def run_self_tests():
    import random
    import string

    def add_noise(im, amount=0.05):
        arr = np.array(im)
        n = int(arr.size * amount)
        for _ in range(n):
            x = random.randrange(arr.shape[1])
            y = random.randrange(arr.shape[0])
            arr[y, x] = 0 if random.random() < 0.5 else 255
        return Image.fromarray(arr)

    cases = [
        "Hola mundo!",
        "https://expo.dev/artifacts/eas/7LVPF7JReevj4BMh91p7w2.apk",
        ''.join(random.choices(string.ascii_letters + string.digits, k=250)),
    ]

    print("\n=== Autopruebas ACDM ===")
    ok = 0
    for label, text in [("corto", cases[0]), ("URL", cases[1]), ("250 chars", cases[2])]:
        img = ACDMGenerator.generate_image(text)
        got = ACDMReader.decode_image(img)
        assert got == text, f"{label}: {got!r} != {text!r}"
        print(f"  OK {label}")
        ok += 1

    text = cases[1]
    img = ACDMGenerator.generate_image(text)
    for angle in (15, 45, 90):
        rot = img.rotate(angle, expand=True, fillcolor='white')
        got = ACDMReader.decode_image(rot)
        assert got == text, f"rot {angle}°: {got!r}"
        print(f"  OK rotación {angle}°")
        ok += 1

    noisy = add_noise(img, 0.05)
    got = ACDMReader.decode_image(noisy)
    assert got == text, f"ruido: {got!r}"
    print("  OK ruido 5%")
    ok += 1
    print(f"=== {ok} pruebas pasadas ===\n")


# ============================================================
# INTERFAZ WEB (Flask + plantilla embebida)
# ============================================================
HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="es">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>ACDM - Anular Code with Data Modulation</title>
    <style>
        * { box-sizing: border-box; }
        body { font-family: 'Segoe UI', system-ui, sans-serif; margin: 0; padding: 20px;
               background: #eef1f6; color: #1a1a2e; }
        .container { max-width: 960px; margin: auto; background: #fff; border-radius: 16px;
                     box-shadow: 0 8px 32px rgba(0,0,0,0.08); overflow: hidden; }
        header { background: linear-gradient(135deg, #1a237e, #3949ab); color: #fff;
                  padding: 24px; text-align: center; }
        header h1 { margin: 0; font-size: 1.6rem; }
        header p { margin: 8px 0 0; opacity: 0.9; font-size: 0.95rem; }
        .tabs { display: flex; background: #f5f6fa; border-bottom: 1px solid #ddd; }
        .tab { flex: 1; text-align: center; padding: 14px; cursor: pointer; font-weight: 600; }
        .tab:hover { background: #e8eaf6; }
        .tab.active { background: #fff; color: #1a237e; border-bottom: 3px solid #1a237e; }
        .panel { padding: 28px; display: none; }
        .panel.active { display: block; }
        textarea { width: 100%; padding: 12px; border: 1px solid #ccc; border-radius: 8px;
                   font-family: ui-monospace, monospace; font-size: 0.95rem; }
        button, .btn { background: #1a237e; color: #fff; border: none; padding: 12px 22px;
                       border-radius: 24px; cursor: pointer; font-weight: 600; margin: 8px 4px 0 0; }
        button:hover, .btn:hover { background: #0d1642; }
        .btn.green { background: #2e7d32; }
        .image-preview { text-align: center; margin-top: 20px; }
        .image-preview img { max-width: 100%; max-height: 420px; border-radius: 8px;
                             border: 1px solid #ddd; }
        .result { background: #e8eaf6; border-radius: 10px; padding: 18px; margin-top: 16px;
                  word-break: break-word; }
        video { width: 100%; max-width: 420px; border-radius: 8px; border: 1px solid #ccc; }
        .info { background: #fff8e1; padding: 14px; border-radius: 8px; margin-top: 16px;
                font-size: 0.88rem; line-height: 1.5; }
        footer { text-align: center; padding: 16px; color: #666; font-size: 0.8rem; }
    </style>
</head>
<body>
<div class="container">
    <header>
        <h1>ACDM</h1>
        <p>Código de anillos concéntricos — sectores rellenos, sync robusto</p>
    </header>
    <div class="tabs">
        <div class="tab active" data-tab="gen">Generar</div>
        <div class="tab" data-tab="read">Leer</div>
    </div>

    <div id="gen" class="panel active">
        <h3>Texto a codificar</h3>
        <textarea id="message" rows="4">Hola mundo!</textarea>
        <button type="button" id="generateBtn">Generar imagen ACDM</button>
        <div id="genResult" class="image-preview"></div>
        <div class="info">
            Soporta textos largos (compresión zlib). Anillo 0: 8 sectores negros + 8 blancos.
            Anillos de datos con sectores tipo <em>pieslice</em>.
        </div>
    </div>

    <div id="read" class="panel">
        <h3>Decodificar ACDM</h3>
        <label class="btn green">Subir imagen
            <input type="file" id="fileInput" accept="image/*" style="display:none">
        </label>
        <button type="button" id="cameraBtn">Cámara</button>
        <div id="cameraPanel" style="display:none; text-align:center; margin-top:16px">
            <video id="video" autoplay playsinline></video><br>
            <button type="button" id="captureBtn">Capturar y decodificar</button>
            <button type="button" id="closeCam">Cerrar</button>
        </div>
        <div id="readResult" class="result">Esperando imagen…</div>
        <div class="info">Tolerante a rotación, escala y descentrado moderado. Revise la consola del servidor para depuración.</div>
    </div>
    <footer>ACDM — Flask + Pillow + NumPy</footer>
</div>
<script>
    document.querySelectorAll('.tab').forEach(tab => {
        tab.addEventListener('click', () => {
            const id = tab.dataset.tab;
            document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
            document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
            tab.classList.add('active');
            document.getElementById(id).classList.add('active');
        });
    });

    function esc(s) {
        return s.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
    }

    document.getElementById('generateBtn').onclick = async () => {
        const msg = document.getElementById('message').value;
        const box = document.getElementById('genResult');
        if (!msg.trim()) { alert('Escriba un mensaje'); return; }
        box.innerHTML = '<p>Generando…</p>';
        const r = await fetch('/generate_base64', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ message: msg })
        });
        const d = await r.json();
        if (d.success) {
            box.innerHTML = `<img src="data:image/png;base64,${d.image}" alt="ACDM">
                <br><a class="btn" href="data:image/png;base64,${d.image}" download="acdm.png">Descargar PNG</a>`;
        } else {
            box.innerHTML = `<p style="color:#c62828">${esc(d.error)}</p>`;
        }
    };

    const readBox = document.getElementById('readResult');
    async function decodeBlob(blob) {
        readBox.innerHTML = '<p>Decodificando…</p>';
        const fd = new FormData();
        fd.append('image', blob);
        const r = await fetch('/decode', { method: 'POST', body: fd });
        const d = await r.json();
        if (d.success) {
            readBox.innerHTML = '<strong>Texto decodificado:</strong><div class="result" style="background:#fff;margin-top:8px">' + esc(d.text) + '</div>';
        } else {
            readBox.innerHTML = '<p style="color:#c62828">' + esc(d.error) + '</p>';
        }
    }

    document.getElementById('fileInput').onchange = e => {
        const f = e.target.files[0];
        if (f) decodeBlob(f);
        e.target.value = '';
    };

    let stream = null;
    document.getElementById('cameraBtn').onclick = async () => {
        const panel = document.getElementById('cameraPanel');
        panel.style.display = 'block';
        try {
            stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'environment' } });
            const v = document.getElementById('video');
            v.srcObject = stream;
            await v.play();
        } catch (err) {
            alert('Cámara: ' + err.message);
            panel.style.display = 'none';
        }
    };
    document.getElementById('captureBtn').onclick = () => {
        const v = document.getElementById('video');
        const c = document.createElement('canvas');
        c.width = v.videoWidth;
        c.height = v.videoHeight;
        c.getContext('2d').drawImage(v, 0, 0);
        c.toBlob(b => b && decodeBlob(b), 'image/jpeg', 0.92);
    };
    document.getElementById('closeCam').onclick = () => {
        if (stream) stream.getTracks().forEach(t => t.stop());
        stream = null;
        document.getElementById('cameraPanel').style.display = 'none';
        document.getElementById('video').srcObject = null;
    };
</script>
</body>
</html>
"""


@app.route('/')
def index():
    return render_template_string(HTML_TEMPLATE)


@app.route('/generate_base64', methods=['POST'])
def generate_base64():
    data = request.get_json(silent=True) or {}
    msg = data.get('message', '')
    if not msg.strip():
        return jsonify(success=False, error='Mensaje vacío')
    try:
        img = ACDMGenerator.generate_image(msg)
        buf = io.BytesIO()
        img.save(buf, format='PNG')
        b64 = base64.b64encode(buf.getvalue()).decode('ascii')
        return jsonify(success=True, image=b64)
    except Exception as e:
        return jsonify(success=False, error=str(e))


_DECODE_ERRORS = (
    'Sync failed', 'Error de CRC', 'Error descompresión', 'Error UTF-8',
    'Datos insuficientes', 'Longitud de datos inválida', 'Longitud inválida',
)


@app.route('/decode', methods=['POST'])
def decode_route():
    if 'image' not in request.files:
        return jsonify(success=False, error='No se recibió imagen')
    f = request.files['image']
    if not f.filename:
        return jsonify(success=False, error='Archivo vacío')
    try:
        img = Image.open(f.stream)
        text = ACDMReader.decode_image(img)
        if any(text.startswith(p) for p in _DECODE_ERRORS):
            return jsonify(success=False, error=text)
        return jsonify(success=True, text=text)
    except Exception as e:
        return jsonify(success=False, error=str(e))


if __name__ == '__main__':
    import sys
    print("=" * 60)
    print("ACDM - http://localhost:5000")
    print("Sectores pieslice | sync coarse-to-fine | zlib + CRC16")
    print("Ejecutar pruebas: python acdm.py --test")
    print("=" * 60)
    if '--test' in sys.argv:
        run_self_tests()
    else:
        app.run(host='0.0.0.0', port=5000, debug=False)
