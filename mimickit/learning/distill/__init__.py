"""Destilacao do aluno (doc 48 F4): Distiller (base), DAggerDistiller e TeacherPool.

Movido sem mudar comportamento de tools/lab/distill_multi.py: mesma ordem de construcao (env, aluno, professores),
mesma ordem de RNG, mesmos prints."""
from learning.distill.teacher_pool import TeacherPool, KICK, NAV, DRIB  # noqa: F401
from learning.distill.distiller import Distiller  # noqa: F401
from learning.distill.dagger import DAggerDistiller  # noqa: F401
