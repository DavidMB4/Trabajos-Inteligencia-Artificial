#!/usr/bin/env python3
"""
Cascarón: esquivar con movimiento en 8 direcciones + registro de datos.


"""

from __future__ import annotations

import csv
import math
import os
import random
from dataclasses import asdict, dataclass
from typing import List, Optional, Tuple

import numpy as np
import pygame

from modelo_dt import cargar_dt, entrenar_dt, hay_dt_guardado, predecir_dt
from modelo_mlp import cargar_mlp, entrenar_mlp, hay_mlp_guardado, predecir_mlp

BASE_W, BASE_H = 1280, 800
WINDOW_FRACTION = 0.90
N_PELOTAS = 2
CSV_NAME = "datos_esquivar.csv"

ACCION_QUIETO = 0
ACCION_ARR = 1
ACCION_ABA = 2
ACCION_IZQ = 3
ACCION_DER = 4
ACCION_ARR_IZQ = 5
ACCION_ARR_DER = 6
ACCION_ABA_IZQ = 7
ACCION_ABA_DER = 8

ACCION_NOMBRES = {
    ACCION_QUIETO: "quieto",
    ACCION_ARR: "arriba",
    ACCION_ABA: "abajo",
    ACCION_IZQ: "izq",
    ACCION_DER: "der",
    ACCION_ARR_IZQ: "arr-izq",
    ACCION_ARR_DER: "arr-der",
    ACCION_ABA_IZQ: "aba-izq",
    ACCION_ABA_DER: "aba-der",
}


def dirs_a_accion(dx: int, dy: int) -> int:
    return {
        (0, 0): ACCION_QUIETO,
        (0, -1): ACCION_ARR,
        (0, 1): ACCION_ABA,
        (-1, 0): ACCION_IZQ,
        (1, 0): ACCION_DER,
        (-1, -1): ACCION_ARR_IZQ,
        (1, -1): ACCION_ARR_DER,
        (-1, 1): ACCION_ABA_IZQ,
        (1, 1): ACCION_ABA_DER,
    }.get((dx, dy), ACCION_QUIETO)


def accion_a_dirs(accion: int) -> Tuple[int, int]:
    return {
        ACCION_QUIETO: (0, 0),
        ACCION_ARR: (0, -1),
        ACCION_ABA: (0, 1),
        ACCION_IZQ: (-1, 0),
        ACCION_DER: (1, 0),
        ACCION_ARR_IZQ: (-1, -1),
        ACCION_ARR_DER: (1, -1),
        ACCION_ABA_IZQ: (-1, 1),
        ACCION_ABA_DER: (1, 1),
    }.get(accion, (0, 0))


def tamano_ventana() -> Tuple[int, int]:
    pygame.display.init()
    info = pygame.display.Info()
    sw = info.current_w or BASE_W
    sh = info.current_h or BASE_H
    w = min(max(BASE_W, int(sw * WINDOW_FRACTION)), max(640, sw - 40))
    h = min(max(BASE_H, int(sh * WINDOW_FRACTION)), max(480, sh - 80))
    return w, h


@dataclass
class Sample:
    ball1_dx: float
    ball1_dy: float
    ball1_vx: float
    ball1_vy: float
    ball2_dx: float
    ball2_dy: float
    ball2_vx: float
    ball2_vy: float
    chase_dx: float
    chase_dy: float
    player_x: float
    player_y: float
    move_dx: int
    move_dy: int
    accion: int


FEATURE_NAMES = [
    "ball1_dx",
    "ball1_dy",
    "ball1_vx",
    "ball1_vy",
    "ball2_dx",
    "ball2_dy",
    "ball2_vx",
    "ball2_vy",
    "chase_dx",
    "chase_dy",
    "player_x",
    "player_y",
    "move_dx",
    "move_dy",
    "accion",
]


@dataclass
class Pelota:
    rect: pygame.Rect
    vx: float
    vy: float


@dataclass
class Perseguidor:
    x: float
    y: float
    radio: float
    velocidad: float

    def hitbox(self) -> pygame.Rect:
        r = int(self.radio)
        return pygame.Rect(int(self.x) - r, int(self.y) - r, r * 2, r * 2)


class Juego:
    def __init__(self) -> None:
        pygame.init()
        self.w, self.h = tamano_ventana()
        self._ventana = (self.w, self.h)
        self.pantalla = pygame.display.set_mode(self._ventana)
        pygame.display.set_caption("Esquivar pelotas")
        self._fullscreen = False

        self.BLANCO = (255, 255, 255)
        self.NEGRO = (0, 0, 0)
        self.GRIS = (200, 200, 200)
        self.AMARILLO = (255, 220, 120)

        self.scale = max(1.0, min(self.w / BASE_W, self.h / BASE_H) * 1.15)
        self.speed = max(3, int(6 * self.scale))
        self.player_size = (int(36 * self.scale), int(52 * self.scale))
        self.ball_size = (int(22 * self.scale), int(22 * self.scale))

        self.fuente = pygame.font.SysFont("Arial", int(24 * self.scale))
        self.fuente_chica = pygame.font.SysFont("Arial", int(18 * self.scale))
        self._cargar_assets()

        self.corriendo = True
        self.modo_auto = False
        self.datos: List[Sample] = []
        self.colisiones = 0
        self.frames_vivos = 0
        self.frame_i = 0
        self.frame_tick = 0

        # Modelos de Machine Learning
        self.modelo = None
        self.modelo_entrenado = False
        self.tipo_modelo = "DT"
        self.modelo_dt = None
        self.modelo_mlp = None
        self.scaler_mlp = None

        self.jugador = pygame.Rect(0, 0, *self.player_size)
        self.pelotas: List[Pelota] = []
        self.perseguidor: Optional[Perseguidor] = None
        self._reset()

    def _cargar_assets(self) -> None:
        def load(path: str, size: Tuple[int, int], color=(180, 180, 180)) -> pygame.Surface:
            try:
                img = pygame.image.load(path).convert_alpha()
                return pygame.transform.smoothscale(img, size)
            except Exception:
                s = pygame.Surface(size, pygame.SRCALPHA)
                s.fill((*color, 255))
                return s

        base = os.path.dirname(os.path.abspath(__file__))
        sp = os.path.join(base, "assets", "sprites")
        gm = os.path.join(base, "assets", "game")
        self.frames = [
            load(os.path.join(sp, f"mono_frame_{i}.png"), self.player_size) for i in (1, 2, 3, 4)
        ]
        self.ball_img = load(os.path.join(sp, "purple_ball.png"), self.ball_size, (160, 100, 255))
        self.ball_img2 = self.ball_img.copy()
        self.ball_img2.fill((255, 120, 40, 80), special_flags=pygame.BLEND_RGBA_ADD)
        self.fondo = load(os.path.join(gm, "fondo2.png"), (self.w, self.h), (30, 35, 50))

    def _reset(self) -> None:
        self.jugador.center = (self.w // 2, self.h // 2)
        self.frames_vivos = 0
        self.pelotas.clear()
        for i in range(N_PELOTAS):
            side = -1 if i % 2 == 0 else 1
            x = int(self.w * 0.1) if side < 0 else int(self.w * 0.9)
            y = random.randint(40, self.h - 40)
            vx = random.uniform(3.5, 7.5) * self.scale * side
            vy = random.uniform(-5.0, 5.0) * self.scale
            if abs(vy) < 1.5 * self.scale:
                vy = 2.5 * self.scale * (1 if i % 2 == 0 else -1)
            self.pelotas.append(Pelota(pygame.Rect(x, y, *self.ball_size), vx, vy))

        ang = random.uniform(0, math.tau)
        dist = min(self.w, self.h) * 0.35
        self.perseguidor = Perseguidor(
            x=self.w / 2 + math.cos(ang) * dist,
            y=self.h / 2 + math.sin(ang) * dist,
            radio=28 * self.scale,
            velocidad=2.8 * self.scale,
        )

    # ---- movimiento ----
    def _dir_teclado(self, keys) -> Tuple[int, int]:
        dx = dy = 0
        if keys[pygame.K_LEFT] or keys[pygame.K_a]:
            dx -= 1
        if keys[pygame.K_RIGHT] or keys[pygame.K_d]:
            dx += 1
        if keys[pygame.K_UP] or keys[pygame.K_w]:
            dy -= 1
        if keys[pygame.K_DOWN] or keys[pygame.K_s]:
            dy += 1
        return max(-1, min(1, dx)), max(-1, min(1, dy))

    def _mover_jugador(self, dx: int, dy: int) -> None:
        self.jugador.x += dx * self.speed
        self.jugador.y += dy * self.speed
        self.jugador.clamp_ip(self.pantalla.get_rect())

    def _mover_pelotas(self) -> None:
        for p in self.pelotas:
            p.rect.x += int(p.vx)
            p.rect.y += int(p.vy)
            if p.rect.left <= 0 or p.rect.right >= self.w:
                p.vx *= -1
                p.rect.x = max(0, min(p.rect.x, self.w - p.rect.w))
            if p.rect.top <= 0 or p.rect.bottom >= self.h:
                p.vy *= -1
                p.rect.y = max(0, min(p.rect.y, self.h - p.rect.h))

    def _mover_perseguidor(self) -> None:
        assert self.perseguidor is not None
        dx = self.jugador.centerx - self.perseguidor.x
        dy = self.jugador.centery - self.perseguidor.y
        dist = math.hypot(dx, dy) or 1.0
        self.perseguidor.x += self.perseguidor.velocidad * dx / dist
        self.perseguidor.y += self.perseguidor.velocidad * dy / dist
        r = self.perseguidor.radio
        self.perseguidor.x = max(r, min(self.w - r, self.perseguidor.x))
        self.perseguidor.y = max(r, min(self.h - r, self.perseguidor.y))

    def _colision(self) -> bool:
        assert self.perseguidor is not None
        if self.jugador.colliderect(self.perseguidor.hitbox()):
            return True
        return any(self.jugador.colliderect(p.rect) for p in self.pelotas)

    # ---- datos ----
    def _feat_pelota(self, p: Pelota) -> Tuple[float, float, float, float]:
        return (
            float(p.rect.centerx - self.jugador.centerx),
            float(p.rect.centery - self.jugador.centery),
            float(p.vx),
            float(p.vy),
        )

    def construir_sample(self, move_dx: int, move_dy: int) -> Sample:
        assert self.perseguidor is not None
        f: List[float] = []
        for i in range(2):
            if i < len(self.pelotas):
                f.extend(self._feat_pelota(self.pelotas[i]))
            else:
                f.extend([0.0, 0.0, 0.0, 0.0])
        return Sample(
            ball1_dx=f[0],
            ball1_dy=f[1],
            ball1_vx=f[2],
            ball1_vy=f[3],
            ball2_dx=f[4],
            ball2_dy=f[5],
            ball2_vx=f[6],
            ball2_vy=f[7],
            chase_dx=float(self.perseguidor.x - self.jugador.centerx),
            chase_dy=float(self.perseguidor.y - self.jugador.centery),
            player_x=float(self.jugador.centerx),
            player_y=float(self.jugador.centery),
            move_dx=int(move_dx),
            move_dy=int(move_dy),
            accion=dirs_a_accion(move_dx, move_dy),
        )

    def registrar(self, move_dx: int, move_dy: int) -> None:
        self.datos.append(self.construir_sample(move_dx, move_dy))

    def exportar_csv(self) -> str:
        if not self.datos:
            return "No hay datos."
        ruta = os.path.join(os.path.dirname(os.path.abspath(__file__)), CSV_NAME)
        with open(ruta, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=FEATURE_NAMES)
            w.writeheader()
            for s in self.datos:
                w.writerow(asdict(s))
        return f"Guardado {CSV_NAME} ({len(self.datos)} filas)."

    # ---- logica y entrenamiento de modelos ----
    def _extraer_features(
        self,
        b1_dx: float, b1_dy: float, b1_vx: float, b1_vy: float,
        b2_dx: float, b2_dy: float, b2_vx: float, b2_vy: float,
        ch_dx: float, ch_dy: float,
        px: float, py: float,
    ) -> List[float]:
        d1 = math.hypot(b1_dx, b1_dy) or 1.0
        d2 = math.hypot(b2_dx, b2_dy) or 1.0
        if d2 < d1:
            b1_dx, b1_dy, b1_vx, b1_vy, d1, b2_dx, b2_dy, b2_vx, b2_vy, d2 = (
                b2_dx, b2_dy, b2_vx, b2_vy, d2, b1_dx, b1_dy, b1_vx, b1_vy, d1
            )
        cd = math.hypot(ch_dx, ch_dy) or 1.0
        return [
            b1_dx, b1_dy, d1, b1_vx, b1_vy,
            b2_dx, b2_dy, d2, b2_vx, b2_vy,
            ch_dx, ch_dy, cd, ch_dx / cd, ch_dy / cd,
            px / self.w, (self.w - px) / self.w,
            py / self.h, (self.h - py) / self.h,
        ]

    def _preparar_dataset(self) -> Tuple[np.ndarray, np.ndarray]:
        X = []
        y = []
        for s in self.datos:
            if s.accion == 0:
                continue
            X.append(self._extraer_features(
                s.ball1_dx, s.ball1_dy, s.ball1_vx, s.ball1_vy,
                s.ball2_dx, s.ball2_dy, s.ball2_vx, s.ball2_vy,
                s.chase_dx, s.chase_dy,
                s.player_x, s.player_y,
            ))
            y.append(s.accion)
        return np.array(X, dtype=np.float32), np.array(y, dtype=np.int32)

    def obtener_features_actuales(self) -> np.ndarray:
        assert self.perseguidor is not None
        f: List[float] = []
        for i in range(2):
            if i < len(self.pelotas):
                f.extend(self._feat_pelota(self.pelotas[i]))
            else:
                f.extend([0.0, 0.0, 0.0, 0.0])
        feats = self._extraer_features(
            f[0], f[1], f[2], f[3],
            f[4], f[5], f[6], f[7],
            float(self.perseguidor.x - self.jugador.centerx),
            float(self.perseguidor.y - self.jugador.centery),
            float(self.jugador.centerx),
            float(self.jugador.centery),
        )
        return np.array([feats], dtype=np.float32)

    def entrenar_arbol(self) -> str:
        X, y = self._preparar_dataset()
        if len(X) < 50:
            return f"Pocos datos activos ({len(X)}). Juega en manual o presiona L para cargar CSV."

        dt, acc = entrenar_dt(X, y)

        self.modelo_dt = dt
        self.modelo = dt
        self.tipo_modelo = "DT"
        self.modelo_entrenado = True
        return f"Arbol entrenado y guardado. Precision en test: {acc:.1f}%"

    def entrenar_mlp(self) -> str:
        X, y = self._preparar_dataset()
        if len(X) < 50:
            return f"Pocos datos activos ({len(X)}). Juega en manual o presiona L para cargar CSV."

        model, scaler, acc = entrenar_mlp(X, y)

        self.modelo_mlp = model
        self.scaler_mlp = scaler
        self.modelo = model
        self.tipo_modelo = "MLP"
        self.modelo_entrenado = True
        return f"Red Neuronal entrenada y guardada. Precision en test: {acc:.1f}%"

    def cargar_arbol(self) -> str:
        dt = cargar_dt()
        if dt is None:
            return "No hay Arbol guardado. Entrena primero con 1."
        self.modelo_dt = dt
        self.modelo = dt
        self.tipo_modelo = "DT"
        self.modelo_entrenado = True
        return "Arbol cargado y activado para Modo Auto."

    def cargar_red(self) -> str:
        model, scaler = cargar_mlp()
        if model is None:
            return "No hay Red Neuronal guardada. Entrena primero con 2."
        self.modelo_mlp = model
        self.scaler_mlp = scaler
        self.modelo = model
        self.tipo_modelo = "MLP"
        self.modelo_entrenado = True
        return "Red Neuronal cargada y activada para Modo Auto."

    def cargar_csv(self) -> str:
        ruta = os.path.join(os.path.dirname(os.path.abspath(__file__)), CSV_NAME)
        if not os.path.exists(ruta):
            return f"No se encontro el archivo {CSV_NAME}."
        try:
            with open(ruta, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                self.datos.clear()
                for r in reader:
                    self.datos.append(Sample(
                        ball1_dx=float(r["ball1_dx"]),
                        ball1_dy=float(r["ball1_dy"]),
                        ball1_vx=float(r["ball1_vx"]),
                        ball1_vy=float(r["ball1_vy"]),
                        ball2_dx=float(r["ball2_dx"]),
                        ball2_dy=float(r["ball2_dy"]),
                        ball2_vx=float(r["ball2_vx"]),
                        ball2_vy=float(r["ball2_vy"]),
                        chase_dx=float(r["chase_dx"]),
                        chase_dy=float(r["chase_dy"]),
                        player_x=float(r["player_x"]),
                        player_y=float(r["player_y"]),
                        move_dx=int(r["move_dx"]),
                        move_dy=int(r["move_dy"]),
                        accion=int(r["accion"])
                    ))
            return f"Cargadas {len(self.datos)} muestras de {CSV_NAME}."
        except Exception as e:
            return f"Error al leer CSV: {e}"

    def decision_auto(self) -> Tuple[int, int]:
        if not self.modelo_entrenado or self.modelo is None:
            return 0, 0

        feats = self.obtener_features_actuales()

        if self.tipo_modelo == "DT":
            accion = predecir_dt(self.modelo, feats)
        else:
            accion = predecir_mlp(self.modelo, self.scaler_mlp, feats)

        return accion_a_dirs(accion)

    # ---- menú ----
    def _dibujar_menu(self, msg: str = "") -> None:
        self.pantalla.fill(self.NEGRO)
        titulo = self.fuente.render("MENU — Esquivar con IA", True, self.BLANCO)
        self.pantalla.blit(titulo, (self.w // 2 - titulo.get_width() // 2, int(40 * self.scale)))

        st_dt = "Listo" if self.modelo_dt is not None else ("Guardado" if hay_dt_guardado() else "No entrenado")
        st_mlp = "Listo" if self.modelo_mlp is not None else ("Guardado" if hay_mlp_guardado() else "No entrenado")

        lineas = [
            "M — Modo Manual",
            f"1 — Entrenar y guardar Arbol (DT)        -> [{st_dt}]",
            f"2 — Entrenar y guardar Red Neuronal (MLP) -> [{st_mlp}]",
            "3 — Cargar y usar Arbol guardado (DT)",
            "4 — Cargar y usar Red Neuronal guardada (MLP)",
            f"A — Modo Auto (jugar con modelo: {self.tipo_modelo})",
            "C — Exportar dataset a CSV",
            "L — Cargar dataset desde CSV",
            "B — Borrar datos en memoria",
            "F — Pantalla completa",
            "Q — Salir",
            "",
            f"Modelo activo para Modo Auto: {self.tipo_modelo}",
            f"Datos acumulados en memoria: {len(self.datos)}",
        ]
        x0 = int(60 * self.scale)
        y = int(105 * self.scale)
        for op in lineas:
            self.pantalla.blit(self.fuente_chica.render(op, True, self.BLANCO), (x0, y))
            y += self.fuente_chica.get_linesize() + 4

        if msg:
            self.pantalla.blit(
                self.fuente_chica.render(msg, True, self.AMARILLO),
                (x0, y + 8),
            )
        pygame.display.flip()

    def mostrar_menu(self) -> None:
        msg = ""
        esperando = True
        while esperando and self.corriendo:
            self._dibujar_menu(msg)
            for e in pygame.event.get():
                if e.type == pygame.QUIT:
                    self.corriendo = False
                    esperando = False
                elif e.type == pygame.KEYDOWN:
                    if e.key == pygame.K_m:
                        self.modo_auto = False
                        self.colisiones = 0
                        self._reset()
                        esperando = False
                    elif e.key == pygame.K_a:
                        if not self.modelo_entrenado or self.modelo is None:
                            msg = "Primero entrena (1/2) o carga (3/4) un modelo."
                        else:
                            self.modo_auto = True
                            self.colisiones = 0
                            self._reset()
                            esperando = False
                    elif e.key in (pygame.K_1, pygame.K_KP1):
                        msg = self.entrenar_arbol()
                    elif e.key in (pygame.K_2, pygame.K_KP2):
                        msg = self.entrenar_mlp()
                    elif e.key in (pygame.K_3, pygame.K_KP3):
                        msg = self.cargar_arbol()
                    elif e.key in (pygame.K_4, pygame.K_KP4):
                        msg = self.cargar_red()
                    elif e.key == pygame.K_l:
                        msg = self.cargar_csv()
                    elif e.key == pygame.K_b:
                        self.datos.clear()
                        msg = "Datos en memoria borrados."
                    elif e.key == pygame.K_c:
                        msg = self.exportar_csv()
                    elif e.key == pygame.K_f:
                        self._toggle_fs()
                    elif e.key == pygame.K_q:
                        self.corriendo = False
                        esperando = False

    def _toggle_fs(self) -> None:
        self._fullscreen = not self._fullscreen
        if self._fullscreen:
            info = pygame.display.Info()
            self.pantalla = pygame.display.set_mode(
                (info.current_w, info.current_h), pygame.FULLSCREEN
            )
        else:
            self.pantalla = pygame.display.set_mode(self._ventana)
        self.w, self.h = self.pantalla.get_size()
        self.fondo = pygame.transform.smoothscale(self.fondo, (self.w, self.h))
        self._reset()

    def _dibujar(self) -> None:
        self.pantalla.blit(self.fondo, (0, 0))
        pygame.draw.line(
            self.pantalla, (255, 255, 255), (self.w // 2, self.h // 2 - 10), (self.w // 2, self.h // 2 + 10), 1
        )
        pygame.draw.line(
            self.pantalla, (255, 255, 255), (self.w // 2 - 10, self.h // 2), (self.w // 2 + 10, self.h // 2), 1
        )

        self.frame_tick += 1
        if self.frame_tick >= 8:
            self.frame_i = (self.frame_i + 1) % len(self.frames)
            self.frame_tick = 0
        self.pantalla.blit(self.frames[self.frame_i], self.jugador.topleft)

        for i, p in enumerate(self.pelotas):
            self.pantalla.blit(self.ball_img if i % 2 == 0 else self.ball_img2, p.rect.topleft)

        assert self.perseguidor is not None
        pygame.draw.circle(
            self.pantalla,
            (220, 60, 60),
            (int(self.perseguidor.x), int(self.perseguidor.y)),
            int(self.perseguidor.radio),
        )
        pygame.draw.circle(
            self.pantalla,
            (255, 200, 200),
            (int(self.perseguidor.x), int(self.perseguidor.y)),
            int(self.perseguidor.radio),
            3,
        )

        modo = f"AUTO ({self.tipo_modelo})" if self.modo_auto else "MANUAL"
        hud = f"[{modo}]  Datos: {len(self.datos)}  Golpes: {self.colisiones}"
        self.pantalla.blit(self.fuente_chica.render(hud, True, self.AMARILLO), (10, 8))

    def jugar(self) -> None:
        reloj = pygame.time.Clock()
        while self.corriendo:
            for e in pygame.event.get():
                if e.type == pygame.QUIT:
                    self.corriendo = False
                    return
                if e.type == pygame.KEYDOWN:
                    if e.key in (pygame.K_ESCAPE, pygame.K_p):
                        return
                    if e.key == pygame.K_q:
                        self.corriendo = False
                        return
                    if e.key == pygame.K_f:
                        self._toggle_fs()

            keys = pygame.key.get_pressed()
            if self.modo_auto:
                dx, dy = self.decision_auto()
            else:
                dx, dy = self._dir_teclado(keys)
                self.registrar(dx, dy)

            self._mover_jugador(dx, dy)
            self._mover_pelotas()
            self._mover_perseguidor()
            self.frames_vivos += 1

            if self._colision():
                self.colisiones += 1
                self._reset()

            self._dibujar()
            pygame.display.flip()
            reloj.tick(45)

    def loop(self) -> None:
        while self.corriendo:
            self.mostrar_menu()
            if self.corriendo:
                self.jugar()
        pygame.quit()


if __name__ == "__main__":
    Juego().loop()
