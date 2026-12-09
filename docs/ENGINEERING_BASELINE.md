# Baseline de engenharia: Oráculo X-37

> Documento de referência para manutenção. Status e capacidades abaixo descrevem apenas o escopo documentado no repositório; não representam certificação, validação independente ou prontidão de produção.

## Identificação e maturidade

- **Projeto:** Oráculo X-37
- **Maturidade observada:** Demonstração em desenvolvimento
- **Organização responsável:** Impulso Digital Soluções em IA
- **Repositório:** https://github.com/felipetjmg1-bit/oraculo-x37

## Escopo verificável

API Flask para treinamento/inferência scikit-learn e servidor MCP independente. Dados sintéticos são usados no treinamento demonstrativo; não é sistema de decisão validado.

## Arquitetura observável

Python; Flask; scikit-learn; MCP. API e servidor MCP são processos separados.

## Instalação e execução

Siga os comandos e pré-requisitos da seção correspondente no [README](../README.md). Não execute comandos presumidos: quando não houver instrução de instalação, registre essa lacuna antes de declarar o projeto reproduzível.

## Plano mínimo de validação

Executar os comandos do README; confirmar instalação limpa, testes existentes, rotas HTTP e handshake MCP em processos separados. Registrar versões e resultados reais antes de publicar badges.

## Segurança, privacidade e limites

Separar dados sintéticos de dados reais; documentar limites de explicabilidade; não usar para decisões de alto impacto sem validação.

## Critérios para declarar uma versão pronta

- [ ] Instalação reproduzível a partir de ambiente limpo.
- [ ] Testes automatizados executados e resultado registrado.
- [ ] Configuração e variáveis de ambiente documentadas, sem segredos versionados.
- [ ] Limitações, dependências externas e dados demonstrativos identificados.
- [ ] Release com changelog, versão e instruções de rollback.
- [ ] Evidências de execução anexadas sem expor dados pessoais ou credenciais.

## Política de atualização

Atualize este documento sempre que arquitetura, dependências, capacidades, limites ou maturidade mudarem. Diferencie claramente **planejado**, **implementado**, **testado** e **validado externamente**.
