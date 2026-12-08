# Vex Engine.cpp — KleidiAI Q8_0 para Android ARM64

Versão estável de referência do projeto para testes no Galaxy A36 5G (Snapdragon 6 Gen 3 / Adreno 710). O caminho padrão mantém **KleidiAI habilitado para Q8_0**; as variantes experimentais DotProd e os testes de polling não fazem parte desta versão principal.

## Resultado de referência

Nos testes anteriores deste projeto, a configuração KleidiAI chegou à faixa de aproximadamente **160 tok/s de prefill** e **11 tok/s de decode** com Gemma 3 1B Q8_0 no Galaxy A36. Esses números são referências observadas no aparelho, não uma garantia: modelo, parâmetros, temperatura, memória disponível e estado do sistema afetam o resultado.

## O que está incluído

- `llama.cpp/`: engine, backend GGML, kernels e testes.
- `app/`: aplicativo Android de benchmark/teste que carrega a biblioteca JNI.
- Preset Release Android ARM64 para o Galaxy A36.
- KleidiAI Q8_0 como caminho padrão; sem bypass experimental.
- Workflow de CI que executa testes host, compila a engine ARM64, valida o binário e gera **um único APK**.

Esta configuração é focada em **CPU**. OpenCL/Vulkan não estão habilitados neste runner.

## Baixar o APK pronto

1. Abra [Actions](../../actions/workflows/build-a36-test-app.yml).
2. Entre na execução mais recente de **Build Engine & Galaxy A36 Test App** com status verde.
3. Na seção **Artifacts**, baixe `vex-engine-a36-q8-kleidiai-best-arm64`.
4. Extraia o ZIP e instale o `app-release.apk` em um Android ARM64.

O artefato só aparece depois que a execução termina com sucesso. O APK é o runner de benchmark deste repositório; para integrar a engine em outro aplicativo, use também os binários nativos e as interfaces JNI correspondentes em `app/`.

## Gerar uma build

Na aba [Actions](../../actions/workflows/build-a36-test-app.yml), selecione **Build Engine & Galaxy A36 Test App** e execute **Run workflow** na branch `main`. O workflow gera apenas a configuração KleidiAI Q8_0, sem matriz de variantes experimentais.

## Benchmark no aparelho

Use o mesmo GGUF Q8_0 e mantenha constantes threads, batch/ubatch, KV cache, repack e estado térmico ao comparar resultados. Compare várias rodadas e use a mediana, separando prefill de decode.

O script de benchmark está em:

```bash
llama.cpp/scripts/bench-galaxy-a36.sh
```

A checagem de instruções no ELF e a presença do marcador KleidiAI validam características do binário; não substituem o teste real no dispositivo.

## Escopo

Este é um projeto de engenharia e benchmark para Android ARM64, não um SDK com API pública estável nem uma distribuição genérica para todos os aparelhos. O preset é direcionado ao Snapdragon 6 Gen 3; outros dispositivos podem exigir ajustes. Não inclua tokens, chaves ou keystores no repositório.
