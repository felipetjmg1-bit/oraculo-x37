# Changelog

Todas as alterações relevantes deste projeto serão registradas aqui.

O formato segue princípios de Keep a Changelog. Versões e datas só serão adicionadas quando uma release correspondente for efetivamente publicada.

## [Unreleased]

- Padronização da documentação de engenharia e critérios de manutenção.
- Registro do plano de validação, segurança e maturidade em `docs/ENGINEERING_BASELINE.md`.

## [Unreleased]

- Corrigida descoberta de pacotes Setuptools para incluir apenas `app*`.
- Fixada a execução de CI em Python 3.11 para compatibilidade das dependências.
- Corrigida a checagem de artefatos para inspecionar somente arquivos versionados, sem sinalizar bytecode gerado pelo próprio CI.
- CI de Python, CI de projeto e evidência de runtime concluídos com sucesso no commit `bbed976`.
