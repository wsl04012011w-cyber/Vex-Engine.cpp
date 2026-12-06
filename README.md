# Vex Engine.cpp — Galaxy A36 CPU optimization

Projeto de engenharia e validação do llama.cpp para testes no Samsung Galaxy A36 5G (Snapdragon 6 Gen 3, ARM64). O foco atual desta configuração é a execução **CPU** e a medição reproduzível de desempenho no dispositivo.

> **Estado atual:** os presets e o runner Android deste branch estão configurados para CPU. OpenCL e Vulkan estão desativados nesta configuração. Este branch ainda não deve ser tratado como uma build com aceleração Adreno habilitada.

## Estrutura

- llama.cpp/: engine, backend GGML, kernels e testes.
- app/: aplicativo Android de teste que carrega a biblioteca JNI.
- llama.cpp/CMakePresets.json: presets Android ARM64 para a configuração A36.
- llama.cpp/scripts/bench-galaxy-a36.sh: harness de benchmark no aparelho.
- .github/workflows/build-a36-test-app.yml: testes host, build NDK ARM64 e APK de teste.

## Build pelo GitHub Actions

1. Abra a aba **Actions** deste repositório.
2. Selecione **Build Engine & Galaxy A36 Test App**.
3. Use **Run workflow** e escolha a branch import/optimizer-a36-20261206 (ou a branch de trabalho desejada).
4. Aguarde os três jobs: testes host, build Android ARM64/checagem de ISA e build do APK.
5. Baixe os artefatos llama-cpp-engine-arm64-a36 e llama-engine-a36-test-runner-apk na execução concluída.

Pushes nas branches main, master e import/** também acionam o workflow quando os caminhos monitorados são alterados. Pull requests com alterações nesses caminhos executam a mesma validação.

## Benchmark no aparelho

Requisitos: Linux/macOS com Android Platform Tools (adb), dispositivo conectado com depuração USB autorizada, binários Android ARM64 compilados e um modelo GGUF local.

```bash
chmod +x llama.cpp/scripts/bench-galaxy-a36.sh
adb devices
./llama.cpp/scripts/bench-galaxy-a36.sh /caminho/modelo.gguf llama.cpp/build-android-arm64-a36-release
```

O script registra RAM e temperaturas, executa o teste de kernels quando o binário está disponível e mede combinações de threads, batch/ubatch e KV cache. Use o mesmo modelo, build, estado térmico e parâmetros ao comparar resultados.

### Comparação de repack

O harness não alterna repacking por variável de ambiente: LLAMA_CPU_REPACK_FORCE não está implementada neste código. Para comparar GGML_CPU_REPACK=ON e OFF, gere duas builds separadas com toolchain, flags, modelo e parâmetros idênticos; depois rode o mesmo benchmark em cada build.

## Interpretação dos resultados

- Prefill e geração devem ser analisados separadamente.
- Faça mais de uma rodada e compare medianas; descarte rodadas afetadas por aquecimento ou throttling.
- Registre versão do modelo/quantização, parâmetros, RAM disponível e temperatura.
- A checagem de instruções no ELF confirma geração de código, não prova que cada kernel seja selecionado em runtime nem garante ganho de velocidade.
- Um build bem-sucedido não substitui teste de estabilidade no Galaxy A36 real.

## Segurança e escopo

Não inclua chaves, tokens, keystores ou arquivos de configuração privados em commits. Este repositório é um ambiente de teste; não representa ainda uma distribuição pronta para produção.
