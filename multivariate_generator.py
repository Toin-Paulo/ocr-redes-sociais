import random
import glob
import platform
from dataclasses import dataclass, field
from PIL import Image, ImageDraw, ImageFont, ImageFilter


# ---------------------------------------------------------------------------
# 1. INTERVALOS VALIDADOS (reproduzindo os limites de Santos, 2024, Seção 3.1)
# ---------------------------------------------------------------------------

ANGLE_RANGE = list(range(-30, 31, 5))  # -30 a 30, passo de 5 (13 valores)

# Cores sólidas (RGB) usadas tanto para fonte quanto para fundo,
# equivalentes às 6 cores do estudo original (Tabela 2)
SOLID_COLORS = {
    "branco": (255, 255, 255),
    "preto": (0, 0, 0),
    "azul": (0, 0, 255),
    "azul_medio": (65, 105, 225),
    "azul_ardosia": (106, 90, 205),
    "azul_escuro": (0, 0, 139),
}

FONT_SIZES = [40, 60, 80]  # pequeno, médio, grande

# Pastas de fontes por sistema operacional. O script detecta automaticamente
# em qual você está rodando (Windows, Linux ou Mac).
FONT_DIRECTORIES = {
    "Windows": [r"C:\Windows\Fonts"],
    "Linux": ["/usr/share/fonts", "/usr/local/share/fonts"],
    "Darwin": ["/Library/Fonts", "/System/Library/Fonts", "~/Library/Fonts"],
}

# Estilos de fonte: cada um tem candidatos por sistema operacional, do mais
# parecido com a fonte original de Santos (2024) até um fallback genérico.
# Ajuste os nomes de arquivo se sua instalação do Windows tiver fontes
# diferentes (varia um pouco por edição/idioma do Windows).
FONT_STYLE_CANDIDATES = {
    "ComicSansMS3": {
        "Windows": ["comic.ttf", "comicbd.ttf"],
        "Linux": ["Comic*", "*comic*"],
    },
    "ModernSerif": {
        "Windows": ["timesbd.ttf", "times.ttf"],
        "Linux": ["*Serif*Bold*", "DejaVuSerif-Bold.ttf"],
    },
    "AppleGaramond": {
        "Windows": ["georgia.ttf"],
        "Linux": ["*Garamond*", "DejaVuSerif.ttf"],
    },
    "Timeless": {
        "Windows": ["arial.ttf"],
        "Linux": ["DejaVuSans.ttf"],
    },
    "TypeMachine": {
        "Windows": ["courbd.ttf", "cour.ttf"],
        "Linux": ["*Mono*Bold*", "DejaVuSansMono-Bold.ttf"],
    },
    "NixieOne": {
        "Windows": ["ariali.ttf"],
        "Linux": ["DejaVuSans-Oblique.ttf"],
    },
    "KGLegoHouse": {
        "Windows": ["arialbd.ttf"],
        "Linux": ["*Bold*"],
    },
    "KGSorryNotSorry": {
        "Windows": ["ariblk.ttf"],
        "Linux": ["*Black*", "DejaVuSans-Bold.ttf"],
    },
}


def _pastas_de_fontes_do_sistema():
    sistema = platform.system()  # 'Windows', 'Linux' ou 'Darwin' (Mac)
    return FONT_DIRECTORIES.get(sistema, FONT_DIRECTORIES["Linux"])


def _resolve_font_path(candidatos_por_so: dict):
    """Tenta localizar uma fonte real no sistema, usando os candidatos
    apropriados para o sistema operacional atual."""
    sistema = platform.system()
    patterns = candidatos_por_so.get(sistema, candidatos_por_so.get("Linux", []))

    for pasta in _pastas_de_fontes_do_sistema():
        for pattern in patterns:
            matches = glob.glob(f"{pasta}/**/{pattern}", recursive=True)
            if matches:
                return matches[0]

    # fallback: qualquer fonte truetype encontrada nas pastas do sistema
    for pasta in _pastas_de_fontes_do_sistema():
        fallback = glob.glob(f"{pasta}/**/*.ttf", recursive=True)
        if fallback:
            return fallback[0]

    return None  # PIL usa a fonte padrão dele se nada for encontrado


FONT_STYLES = {
    name: _resolve_font_path(candidatos)
    for name, candidatos in FONT_STYLE_CANDIDATES.items()
}

IMAGE_DIMENSIONS = (1080, 1350)  # fixo (aspecto "dimensão" não combinado)


# ---------------------------------------------------------------------------
# 2. CONFIGURAÇÃO SORTEADA POR IMAGEM
# ---------------------------------------------------------------------------

@dataclass
class NoiseConfig:
    angle: int
    font_style_name: str
    font_path: str
    font_size: int
    font_color_name: str
    font_color: tuple
    background_name: str
    background_color: tuple
    shadow: bool

    def as_dict(self):
        return {
            "angulo": self.angle,
            "estilo_fonte": self.font_style_name,
            "tamanho_fonte": self.font_size,
            "cor_fonte": self.font_color_name,
            "plano_fundo": self.background_name,
            "sombra": self.shadow,
        }


def sample_multivariate_config(seed=None) -> NoiseConfig:
    """Sorteia uma combinação de todos os aspectos, cada um dentro do
    intervalo individualmente validado por Santos (2024)."""
    rng = random.Random(seed)

    font_style_name = rng.choice(list(FONT_STYLES.keys()))
    font_color_name = rng.choice(list(SOLID_COLORS.keys()))
    background_name = rng.choice(list(SOLID_COLORS.keys()))

    # restrição simples de contraste mínimo: evita fonte e fundo
    # praticamente idênticos, o que produziria uma imagem sem
    # informação nenhuma (não é "ruído realista", é ausência de texto)
    while background_name == font_color_name:
        background_name = rng.choice(list(SOLID_COLORS.keys()))

    return NoiseConfig(
        angle=rng.choice(ANGLE_RANGE),
        font_style_name=font_style_name,
        font_path=FONT_STYLES[font_style_name],
        font_size=rng.choice(FONT_SIZES),
        font_color_name=font_color_name,
        font_color=SOLID_COLORS[font_color_name],
        background_name=background_name,
        background_color=SOLID_COLORS[background_name],
        shadow=rng.choice([True, False]),
    )


# ---------------------------------------------------------------------------
# 3. RENDERIZAÇÃO DA IMAGEM
# ---------------------------------------------------------------------------

def wrap_text(draw, text, font, max_width):
    """Quebra de linha simples respeitando a largura máxima (equivalente
    em espírito ao Algoritmo 3.1 de Santos, 2024, mas simplificado)."""
    words = text.split()
    lines, current = [], ""
    for word in words:
        trial = f"{current} {word}".strip()
        bbox = draw.textbbox((0, 0), trial, font=font)
        if bbox[2] - bbox[0] <= max_width or not current:
            current = trial
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    return "\n".join(lines)


def render_image(text: str, config: NoiseConfig) -> Image.Image:
    width, height = IMAGE_DIMENSIONS
    margin = 150 if config.angle != 0 else 5

    # Camada de texto (rotacionada separadamente e depois colada)
    layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)

    try:
        font = ImageFont.truetype(config.font_path, config.font_size)
    except Exception:
        font = ImageFont.load_default()

    wrapped = wrap_text(draw, text, font, width - 2 * margin)

    # sombra: desenhada primeiro, levemente deslocada
    text_pos = (margin, height // 3)
    if config.shadow:
        shadow_color = (0, 0, 0, 160)
        draw.multiline_text(
            (text_pos[0] + 4, text_pos[1] + 4), wrapped, font=font, fill=shadow_color
        )

    draw.multiline_text(text_pos, wrapped, font=font, fill=config.font_color + (255,))

    rotated_layer = layer.rotate(config.angle, expand=False, resample=Image.BICUBIC)

    base = Image.new("RGB", (width, height), config.background_color)
    base.paste(rotated_layer, (0, 0), rotated_layer)
    return base


# ---------------------------------------------------------------------------
# 4. CHECAGEM HEURÍSTICA DE LEGIBILIDADE (proxy automático)
# ---------------------------------------------------------------------------

def contrast_ratio(color_a, color_b):
    """Aproximação simples de contraste (luminância relativa, WCAG-like).
    Serve como filtro automático PRÉVIO à checagem humana descrita na
    metodologia (Seção 3.1) -- não substitui a validação manual."""

    def luminance(rgb):
        r, g, b = [c / 255.0 for c in rgb]
        return 0.2126 * r + 0.7152 * g + 0.0722 * b

    l1, l2 = luminance(color_a), luminance(color_b)
    lighter, darker = max(l1, l2), min(l1, l2)
    return (lighter + 0.05) / (darker + 0.05)


def passes_automatic_legibility_filter(config: NoiseConfig, min_contrast=2.5) -> bool:
    """Filtro automático barato para descartar combinações obviamente
    ilegíveis ANTES de gastar tempo de revisão humana na amostra de 10%."""
    return contrast_ratio(config.font_color, config.background_color) >= min_contrast


# ---------------------------------------------------------------------------
# 5. DEMONSTRAÇÃO
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import os

    # -----------------------------------------------------------------
    # Diagnóstico: mostra quais fontes foram encontradas no seu sistema
    # ANTES de gerar qualquer imagem. Se aparecer "None", o PIL vai cair
    # no fallback (fonte padrão, sem estilo) para aquele estilo -- ainda
    # funciona, mas reduz a variabilidade de estilos do experimento.
    # -----------------------------------------------------------------
    print(f"Sistema operacional detectado: {platform.system()}")
    print("Fontes localizadas:")
    for nome, caminho in FONT_STYLES.items():
        status = caminho if caminho else "NÃO ENCONTRADA (usará fonte padrão)"
        print(f"  {nome}: {status}")
    print()

    sample_texts = [
        "Vacina experimental causa efeitos colaterais graves, aponta estudo não publicado",
        "Governo anuncia novo pacote de auxílio emergencial para famílias de baixa renda",
        "Cientistas descobrem nova espécie de anfíbio na Mata Atlântica",
    ]

    output_dir = "demo_output"  # pasta relativa: cria dentro da pasta atual
    os.makedirs(output_dir, exist_ok=True)

    n_images_per_text = 3
    generated, rejected_by_filter = 0, 0

    for i, text in enumerate(sample_texts):
        for j in range(n_images_per_text):
            config = sample_multivariate_config(seed=i * 100 + j)

            if not passes_automatic_legibility_filter(config):
                rejected_by_filter += 1
                # sorteia novamente até passar no filtro automático
                tries = 0
                while not passes_automatic_legibility_filter(config) and tries < 10:
                    config = sample_multivariate_config(seed=None)
                    tries += 1

            img = render_image(text, config)
            fname = os.path.join(output_dir, f"noticia{i}_amostra{j}.jpg")
            img.save(fname, quality=90)
            generated += 1
            print(f"[OK] {fname} -> {config.as_dict()}")

    print(f"\nTotal gerado: {generated} | Rejeitadas pelo filtro automático: {rejected_by_filter}")