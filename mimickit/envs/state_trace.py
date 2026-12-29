"""Grava os movimentos dos testes periodicos do treino para virar video depois (tools/multirobo/wandb_sync.py).

Desligado por padrao; liga com a variavel de ambiente MR_TRACE_DIR. So le o estado da simulacao: nao sorteia
nada nem muda obs, recompensa ou reset. Um arquivo por teste, na ordem (trace_0000.npz <-> 1a linha do log.txt),
com um env de cada corpo do conjunto ate o fim do primeiro episodio. Quaternions xyzw.
"""

import os

import numpy as np
import torch


class StateTrace:

    def __init__(self, out_dir, names, char_files, dt, max_steps=450):
        self._dir, self._dt, self._max = out_dir, dt, max_steps
        self._names, self._files = list(names), list(char_files)
        self._count, self._rows = 0, None
        os.makedirs(out_dir, exist_ok=True)
        return

    def start(self):
        self._rows = []
        return

    def add(self, values):
        """values: {nome: tensor [num_envs, ...]}, estado depois do passo e antes do reset."""
        if (self._rows is None or len(self._rows) >= self._max):
            return
        n = len(self._names)
        self._rows.append({k: v[:n].detach().clone() for k, v in values.items()})
        return

    def stop(self):
        rows, self._rows = self._rows, None
        if (not rows):
            return
        data = {k: torch.stack([r[k] for r in rows]).cpu().numpy() for k in rows[0]}
        path = os.path.join(self._dir, "trace_{:04d}.npz".format(self._count))
        # escrita atomica: o processo dos videos pode estar olhando a pasta
        with open(path + ".tmp", "wb") as f:
            np.savez_compressed(f, names=self._names, char_files=self._files, dt=self._dt, **data)
        os.replace(path + ".tmp", path)
        self._count += 1
        return
