
import math
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
import torch
import comfy.sd
import comfy.utils

class MiniMaxH3FolderLora:
    """Select one H3 model LoRA from a folder and apply it by ordinal index."""

    SAFE_EXTENSIONS = {".safetensors"}

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "folder_path": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "tooltip": "Folder containing MiniMax H3 .safetensors LoRAs.",
                    },
                ),
                "index": (
                    "INT",
                    {
                        "default": 1,
                        "min": 1,
                        "step": 1,
                        "tooltip": "One-based LoRA ordinal after alphabetical sorting.",
                    },
                ),
                "step": (
                    "INT",
                    {
                        "default": 1,
                        "min": 1,
                        "step": 1,
                        "tooltip": "Select index × step; useful when iterating a batch.",
                    },
                ),
                "strength_lora": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": -100.0,
                        "max": 100.0,
                        "step": 0.01,
                    },
                ),
            }
        }

    RETURN_TYPES = ("MODEL", "STRING", "STRING", "INT")
    RETURN_NAMES = ("model", "lora_path", "lora_name", "count")
    FUNCTION = "apply"
    CATEGORY = "LazNodes/loaders"
    DESCRIPTION = (
        "Loads a .safetensors LoRA selected from a folder and applies it to "
        "the MiniMax H3 diffusion model only."
    )

    @classmethod
    def _files(cls, folder_path):
        folder_text = str(folder_path or "").strip().strip('"').strip("'")
        folder = Path(folder_text).expanduser()
        if not folder.is_dir():
            raise ValueError(
                f"MiniMaxH3_FolderLora: folder not found or not a directory: {folder}"
            )
        files = sorted(
            (
                path for path in folder.iterdir()
                if path.is_file() and path.suffix.lower() in cls.SAFE_EXTENSIONS
            ),
            key=lambda path: path.name.lower(),
        )
        if not files:
            raise ValueError(
                f"MiniMaxH3_FolderLora: no .safetensors LoRAs found in: {folder}"
            )
        return files

    @classmethod
    def IS_CHANGED(cls, model, folder_path, index, step, strength_lora):
        """Invalidate cache when the selected LoRA file changes on disk."""
        try:
            files = cls._files(folder_path)
            selected = files[int(index) * int(step) - 1]
            stat = selected.stat()
            return f"{selected.resolve()}:{stat.st_mtime_ns}:{stat.st_size}:{strength_lora}"
        except Exception:
            # Let apply() provide the user-facing validation error.
            return float("NaN")

    def apply(self, model, folder_path, index, step, strength_lora):
        files = self._files(folder_path)
        effective_index = int(index) * int(step)
        selected_index = effective_index - 1
        if selected_index < 0 or selected_index >= len(files):
            raise ValueError(
                "MiniMaxH3_FolderLora: index %d with step %d selects item "
                "#%d, but valid selected items are 1..%d."
                % (int(index), int(step), effective_index, len(files))
            )

        selected = files[selected_index]
        try:
            lora_path = os.path.normpath(str(selected.resolve()))
        except OSError:
            lora_path = os.path.normpath(str(selected.absolute()))
        lora_name = selected.stem

        if float(strength_lora) == 0.0:
            return (model, lora_path, lora_name, len(files))

        lora, metadata = comfy.utils.load_torch_file(
            lora_path, safe_load=True, return_metadata=True
        )
        model_lora, _ = comfy.sd.load_lora_for_models(
            model,
            None,
            lora,
            float(strength_lora),
            0.0,
            lora_metadata=metadata,
        )
        return (model_lora, lora_path, lora_name, len(files))

class MiniMaxH3VideoGrid:
    """Build a video contact-sheet grid and return every frame as IMAGE."""

    VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "folder_path": ("STRING", {"default": "", "multiline": False}),
                "grid_mode": (
                    ["manual", "auto"],
                    {"default": "auto", "tooltip": "Auto uses one near-square grid for all matching videos."},
                ),
                "columns": ("INT", {"default": 4, "min": 1, "max": 32, "step": 1}),
                "rows": ("INT", {"default": 4, "min": 1, "max": 32, "step": 1}),
                "tile_height": ("INT", {"default": 528, "min": 32, "max": 2160, "step": 2}),
                "save_grid": ("BOOLEAN", {"default": False}),
                "output_path": ("STRING", {"default": "", "multiline": False}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    FUNCTION = "build"
    CATEGORY = "LazNodes/utils"
    DESCRIPTION = "Returns every frame of one video grid as IMAGE. grid.mp4 is saved only when save_grid is enabled."

    @staticmethod
    def _clean_path(value):
        return str(value or "").strip().strip('"').strip("'")

    @classmethod
    def _videos(cls, folder_path):
        folder = Path(cls._clean_path(folder_path)).expanduser()
        if not folder.is_dir():
            raise ValueError(f"MiniMaxH3_VideoGrid: folder not found or not a directory: {folder}")
        files = sorted(
            (
                path for path in folder.iterdir()
                if path.is_file()
                and path.suffix.lower() in cls.VIDEO_EXTENSIONS
                and not path.stem.lower().startswith("grid")
            ),
            key=lambda item: item.name.lower(),
        )
        if not files:
            raise FileNotFoundError(
                f"MiniMaxH3_VideoGrid: no supported videos found in {folder}"
            )
        return files

    @staticmethod
    def _auto_layout(count):
        columns = max(1, int(math.ceil(math.sqrt(max(1, count)))))
        return columns, max(1, int(math.ceil(count / float(columns))))

    @staticmethod
    def _ffmpeg():
        candidate = shutil.which("ffmpeg")
        if candidate:
            return candidate
        fallback = Path(r"C:\ffmpeg\bin\ffmpeg.exe")
        if fallback.is_file():
            return str(fallback)
        raise FileNotFoundError("MiniMaxH3_VideoGrid: FFmpeg was not found.")

    @staticmethod
    def _export_grid(videos, columns, rows, tile_height, ffmpeg, output):
        tile_width = max(2, int(round(tile_height * 16 / 9)) // 2 * 2)
        try:
            command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y"]
            for video in videos:
                command.extend(("-i", str(video)))
            filters = [
                f"[{index}:v]scale={tile_width}:{tile_height}:force_original_aspect_ratio=decrease,pad={tile_width}:{tile_height}:(ow-iw)/2:(oh-ih)/2:color=black,setsar=1[v{index}]"
                for index in range(len(videos))
            ]
            labels = "".join(f"[v{index}]" for index in range(len(videos)))
            layout = []
            for index in range(len(videos)):
                x = (index % columns) * tile_width
                y = (index // columns) * tile_height
                layout.append(f"{x}_{y}")
            graph = (
                ";".join(filters)
                + ";"
                + labels
                + f"xstack=inputs={len(videos)}:layout={'|'.join(layout)}:fill=black[stack]"
                + f";[stack]pad={columns * tile_width}:{rows * tile_height}:0:0:color=black[v]"
            )
            command.extend((
                "-filter_complex", graph,
                "-map", "[v]",
                "-an",
                "-c:v", "libx264",
                "-preset", "medium",
                "-crf", "18",
                "-pix_fmt", "yuv420p",
                "-movflags", "+faststart",
                str(output),
            ))
            subprocess.run(command, check=True, capture_output=True, text=True)
        except subprocess.CalledProcessError as exc:
            detail = (exc.stderr or exc.stdout or "FFmpeg failed without diagnostics.").strip()
            raise RuntimeError(f"MiniMaxH3_VideoGrid: FFmpeg failed:\n{detail}") from exc

    @staticmethod
    def _load_grid_frames(video_path, width, height, ffmpeg):
        import numpy as np

        command = [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-i", str(video_path),
            "-map", "0:v:0", "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
        ]
        try:
            decoded = subprocess.run(command, check=True, capture_output=True)
        except subprocess.CalledProcessError as exc:
            detail = (exc.stderr or b"FFmpeg failed without diagnostics.").decode("utf-8", "replace").strip()
            raise RuntimeError(f"MiniMaxH3_VideoGrid: could not decode grid frames:\n{detail}") from exc

        frame_bytes = width * height * 3
        if not decoded.stdout or len(decoded.stdout) % frame_bytes:
            raise RuntimeError(
                "MiniMaxH3_VideoGrid: decoded grid data does not match the expected frame size."
            )
        frames = np.frombuffer(decoded.stdout, dtype=np.uint8).reshape((-1, height, width, 3))
        return torch.from_numpy(frames.copy()).to(dtype=torch.float32).div_(255.0)

    @classmethod
    def IS_CHANGED(cls, folder_path, grid_mode, columns, rows, tile_height, save_grid, output_path):
        try:
            videos = cls._videos(folder_path)
            return json.dumps(
                [grid_mode, columns, rows, tile_height, save_grid, output_path,
                 [f"{path.resolve()}:{path.stat().st_mtime_ns}:{path.stat().st_size}" for path in videos]],
                separators=(",", ":"),
            )
        except Exception:
            return float("NaN")

    def build(self, folder_path, grid_mode, columns, rows, tile_height, save_grid, output_path):
        videos = self._videos(folder_path)
        columns, rows = int(columns), int(rows)
        if str(grid_mode).lower() == "auto":
            columns, rows = self._auto_layout(len(videos))
        else:
            # Keep the chosen column count and extend the grid downward when
            # the folder has more videos than the selected grid can hold.
            rows = max(rows, int(math.ceil(len(videos) / float(columns))))

        ffmpeg = self._ffmpeg()
        temporary = None
        if save_grid:
            destination = self._clean_path(output_path)
            output_folder = Path(destination).expanduser() if destination else Path(self._clean_path(folder_path)).expanduser()
            if not output_folder.is_dir():
                raise ValueError(f"MiniMaxH3_VideoGrid: output path is not a directory: {output_folder}")
            output = output_folder / "grid.mp4"
        else:
            fd, name = tempfile.mkstemp(suffix=".mp4")
            os.close(fd)
            temporary = Path(name)
            output = temporary

        tile_height = int(tile_height)
        tile_width = max(2, int(round(tile_height * 16 / 9)) // 2 * 2)
        try:
            self._export_grid(videos, columns, rows, tile_height, ffmpeg, output)
            return (self._load_grid_frames(output, columns * tile_width, rows * tile_height, ffmpeg),)
        finally:
            if temporary is not None:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError:
                    pass


NODE_CLASS_MAPPINGS = {
    "MiniMaxH3_FolderLora": MiniMaxH3FolderLora,
    "MiniMaxH3_VideoGrid": MiniMaxH3VideoGrid
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "minimax_h3_prompt_greek": "H3 Prompt Translate Simple",
    "MiniMaxH3_BaseModel": "MiniMaxH3 Base Model"
}
