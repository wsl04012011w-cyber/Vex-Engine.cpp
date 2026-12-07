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
4. Aguarde os testes host, a checagem de ISA ARM64 e as três builds de APK (2x, 4x e 8x).
5. Baixe os artefatos `vex-engine-a36-q8-unroll-2x-arm64`, `vex-engine-a36-q8-unroll-4x-arm64` e `vex-engine-a36-q8-unroll-8x-arm64` na execução concluída.

Pushes nas branches main, master e import/** também acionam o workflow quando os caminhos monitorados são alterados. Pull requests com alterações nesses caminhos executam a mesma validação.

## Variantes do kernel Q8_0 (decode)

A CI gera quatro APKs de controle/comparação:
- `vex-engine-a36-q8-kleidiai-control-arm64`: mantém o dispatch Q8_0 do KleidiAI habilitado.
- `vex-engine-a36-q8-unroll-2x-arm64`
- `vex-engine-a36-q8-unroll-4x-arm64`
- `vex-engine-a36-q8-unroll-8x-arm64`

Os APKs 2x/4x/8x contornam **somente o dispatch KleidiAI para pesos Q8_0** na operação GEMV/MUL_MAT, forçando o caminho `ggml_vec_dot_q8_0_q8_0` que contém a variante selecionada. O dispatch KleidiAI para os outros tipos, incluindo Q4 e Q6_K, permanece ativo. O APK de controle mantém o dispatch Q8_0 do KleidiAI. Assim é possível comparar a implementação existente contra as variantes experimentais, sem confundir geração de código com execução efetiva.

O fator controla quantos blocos de 32 valores são processados por iteração e quantos acumuladores independentes são mantidos. O valor 4x continua sendo o padrão local; a CI define `VEX_Q8_UNROLL=2|4|8` e `VEX_Q8_EXPERIMENT=ON|OFF`. O benchmark GGUF identifica o fator como `q8DotprodUnroll` e informa se KleidiAI foi contornado em `q8KleidiaiBypassed`.

Para comparar no Galaxy A36, instale e teste cada APK separadamente usando o mesmo GGUF Q8_0, afinidade P-core, batch/ubatch, repack e KV cache. Primeiro compare 2T, 3T e 4T no APK 4x experimental; depois fixe a melhor configuração de threads e compare o controle KleidiAI contra 2x, 4x e 8x. Faça pelo menos três rodadas por variante, alternando a ordem para reduzir viés térmico. Compare a mediana de **Decode tok/s**, não a melhor rodada isolada. Não mude para Q4: o objetivo é manter os pesos Q8_0.

O loop 8x usa maior pressão de registradores; ele é experimental e não será promovido a padrão sem ganho repetível e sem perda de estabilidade. O caminho I8MM `nrc == 2` não é alterado.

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
