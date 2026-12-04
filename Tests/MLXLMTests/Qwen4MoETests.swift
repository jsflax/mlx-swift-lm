// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXNN
import XCTest

@testable import MLXLLM
@testable import MLXLMCommon
@testable import MLXVLM

final class Qwen4MoETests: XCTestCase {

    // MARK: - Helpers

    private var configurationData: Data { Data(Qwen4MoEReferenceValues.configuration.utf8) }

    private func configuration() throws -> Qwen4MoEConfiguration {
        let configuration = try JSONDecoder.json5().decode(
            Qwen4MoEConfiguration.self, from: configurationData)
        try configuration.validateModelConfiguration()
        return configuration
    }

    /// The Python model's checkpoint, weights in sorted name order as in
    /// tools/qwen4-moe-reference.py.
    private func referenceCheckpoint() -> [String: MLXArray] {
        var weights = [String: MLXArray]()
        for (i, (name, shape)) in Qwen4MoEReferenceValues.parameters.enumerated() {
            let indices = MLXArray(Int32(0) ..< Int32(shape.reduce(1, *)))
            var values = ((indices * 7 + Int32(i * 13)) % 97 - 48).asType(.float32) / 256
            if shape.count == 1 && name.hasSuffix(".weight") {
                values = values + 1
            }
            weights[name] = values.reshaped(shape)
        }
        return weights
    }

    private func load(_ model: Module, _ weights: [String: MLXArray]) throws {
        try model.update(parameters: ModuleParameters.unflattened(weights), verify: [.all])
        eval(model)
    }

    private func referenceModel() throws -> Qwen4MoE {
        let model = Qwen4MoE(try configuration())
        try load(model, try model.sanitize(weights: referenceCheckpoint()))
        return model
    }

    private var tokens: MLXArray {
        MLXArray(Qwen4MoEReferenceValues.tokens).reshaped(1, -1)
    }

    /// The reference image as the processor's patch rows, and its grid.
    private var image: LMInput.ProcessedImage {
        let shape = Qwen4MoEReferenceValues.imageShape
        let indices = MLXArray(Int32(0) ..< Int32(shape.reduce(1, *)))
        let pixels = (((indices * 13) % 101 - 50).asType(.float32) / 64).reshaped(shape)
        let (c, p, m, t) = (shape[0], 16, 2, 2)
        let (gh, gw) = (shape[1] / p, shape[2] / p)
        var x = pixels.reshaped(c, gh / m, m, p, gw / m, m, p).transposed(1, 4, 2, 5, 0, 3, 6)
        x = broadcast(expandedDimensions(x, axis: 5), to: [gh / m, gw / m, m, m, c, t, p, p])
        return .init(pixels: x.reshaped(gh * gw, -1), frames: [THW(1, gh, gw)])
    }

    /// The last logits `[1, V]` of a prefill of the first `length` tokens, with the image
    /// once its tokens are all in.
    private func prefill(
        _ model: Qwen4MoE, length: Int, cache: [KVCache], stepSize: Int = 4
    ) throws -> MLXArray {
        let input = LMInput(
            text: .init(tokens: tokens[0..., ..<length]), image: length > 3 ? image : nil)
        switch try model.prepare(
            input, cache: cache, state: nil, prefill: .init(stepSize: stepSize))
        {
        case .logits(let output):
            return output.logits[0..., -1]
        case .tokens(let rest):
            return model(rest, cache: cache, state: nil).logits[0..., -1]
        }
    }

    private func decode(_ model: Qwen4MoE, token: Int32, cache: [KVCache]) -> MLXArray {
        model(LMInput.Text(tokens: MLXArray([token]).reshaped(1, 1)), cache: cache, state: nil)
            .logits[0..., -1]
    }

    private func assertMatchesReference(
        _ logits: MLXArray, _ label: String, file: StaticString = #filePath, line: UInt = #line
    ) throws {
        let actual = [
            "logits": logits[.ellipsis, ..<Qwen4MoEReferenceValues.vocabularySlice],
            "logsumexp": logits.logSumExp(axis: -1),
        ]
        for (key, array) in actual {
            let values = try XCTUnwrap(Qwen4MoEReferenceValues.outputs[key], key)
            XCTAssertEqual(array.size, values.count, key, file: file, line: line)
            let difference = abs(array - MLXArray(values, array.shape)).max().item(Float.self)
            XCTAssertLessThan(difference, 1e-4, "\(label) \(key)", file: file, line: line)
        }
    }

    // MARK: - Configuration and registries

    func testRegistriesCreateBothModels() async throws {
        let vlm = try await VLMTypeRegistry.shared.createModel(
            configuration: configurationData, modelType: "qwen4_moe")
        XCTAssertTrue(vlm is Qwen4MoE)
        XCTAssertEqual(vlm.toolCallFormat, .xmlFunction)
        XCTAssertEqual(vlm.reasoningConfig, QwenReasoningProtocol.tagged)

        let llm = try await LLMTypeRegistry.shared.createModel(
            configuration: configurationData, modelType: "qwen4_moe")
        XCTAssertTrue(llm is Qwen4ExpModel)

        // transformers saves the text-only model without `text_config`.
        let root = try XCTUnwrap(
            JSONSerialization.jsonObject(with: configurationData) as? [String: Any])
        var text = try XCTUnwrap(root["text_config"] as? [String: Any])
        text["model_type"] = "qwen4_moe_text"
        let textOnly = try await LLMTypeRegistry.shared.createModel(
            configuration: try JSONSerialization.data(withJSONObject: text),
            modelType: "qwen4_moe_text")
        XCTAssertTrue(textOnly is Qwen4ExpModel)
    }

    func testProcessorResolvesToQwen3VL() throws {
        let processorType = try VLMProcessorLoadingRegistry.shared.processorType(
            for: VLMProcessorLoadingContext(
                modelId: "mlx-community/Qwen4-35B-A3B-4bit", modelType: "qwen4_moe",
                configurationData: configurationData),
            declaredProcessorType: nil)
        XCTAssertEqual(processorType, "Qwen3VLProcessor")
    }

    func testReleasedConfigurationDecodes() throws {
        // Qwen/Qwen4-35B-A3B config.json; `layer_types` repeats 3 linear + 1 full.
        let layerTypes = Array(
            Array(
                repeating: [
                    "linear_attention", "linear_attention", "linear_attention", "full_attention",
                ], count: 10
            ).joined())
        let layerTypesJSON = layerTypes.map { "\"\($0)\"" }.joined(separator: ",")
        let json = """
            {
              "architectures": ["Qwen4MoeForConditionalGeneration"],
              "image_token_id": 248056, "language_model_only": false, "model_type": "qwen4_moe",
              "tie_word_embeddings": false, "video_token_id": 248057,
              "vision_end_token_id": 248054, "vision_start_token_id": 248053,
              "text_config": {
                "attention_bias": false, "attention_dropout": 0.0, "bos_token_id": 248044,
                "dtype": "bfloat16", "eos_token_id": 248044, "full_attention_interval": 4,
                "hc_count": 4, "hc_lowrank": 256, "head_dim": 256, "heads_per_ngram": 8,
                "hidden_act": "silu", "hidden_size": 2048, "indexer_budget": 2048,
                "indexer_compress_ratio": 4, "indexer_head_dim": 128, "indexer_kv_heads": 1,
                "indexer_n_heads": 4, "initializer_range": 0.02,
                "layer_types": [\(layerTypesJSON)],
                "linear_conv_kernel_dim": 4, "linear_key_head_dim": 128,
                "linear_num_key_heads": 16, "linear_num_value_heads": 32,
                "linear_value_head_dim": 128, "make_ngram_vocab_size_divisible_by": 512,
                "mamba_ssm_dtype": "float32", "max_position_embeddings": 1048576,
                "model_type": "qwen4_moe_text", "moe_intermediate_size": 512,
                "mtp": {
                  "hybrid": true, "layer_types": ["full_attention"],
                  "mtp_use_hidden_state_from_layer": null, "num_hidden_layers": 1,
                  "rope_theta": 10000000
                },
                "mtp_num_hidden_layers": 1, "mtp_use_dedicated_embeddings": false,
                "ngram_size": 3, "ngram_vocab_size_base": 10000000, "num_attention_heads": 16,
                "num_experts": 256, "num_experts_per_tok": 8, "num_hidden_layers": 40,
                "num_key_value_heads": 2, "output_gate_type": "sigmoid",
                "output_router_logits": false, "pad_token_id": null,
                "partial_rotary_factor": 0.25, "ple_conv_kernel_size": 4, "ple_embed_dim": 2048,
                "ple_layer_ids": [2], "rms_norm_eps": 1e-06,
                "rope_parameters": {
                  "mrope_interleaved": true, "mrope_section": [11, 11, 10],
                  "partial_rotary_factor": 0.25, "rope_theta": 10000000, "rope_type": "default"
                },
                "router_aux_loss_coef": 0.001, "shared_expert_intermediate_size": 512,
                "split_ngram_parts": 128, "tie_word_embeddings": false, "use_cache": true,
                "vocab_size": 248320
              },
              "vision_config": {
                "deepstack_visual_indexes": [], "depth": 27, "hidden_act": "gelu_pytorch_tanh",
                "hidden_size": 1152, "in_channels": 3, "initializer_range": 0.02,
                "intermediate_size": 4304, "model_type": "qwen4_moe_vision", "num_heads": 16,
                "num_position_embeddings": 2304, "out_hidden_size": 2048, "patch_size": 16,
                "spatial_merge_size": 2, "temporal_patch_size": 2
              }
            }
            """
        let configuration = try JSONDecoder.json5().decode(
            Qwen4MoEConfiguration.self, from: Data(json.utf8))
        try configuration.validateModelConfiguration()
        let text = configuration.text.text
        XCTAssertEqual(text.layerTypes, layerTypes)
        XCTAssertEqual(text.eosTokenId, 248044)
        XCTAssertEqual(text.mropeSection, [11, 11, 10])
        XCTAssertEqual(text.partialRotaryFactor, 0.25)
        XCTAssertEqual(text.numExperts, 256)
        XCTAssertEqual(configuration.vision.depth, 27)
        XCTAssertEqual(configuration.imageTokenId, 248056)
        XCTAssertEqual(configuration.visionStartTokenId, 248053)

        // transformers saves the attention layers as `indexed_attention`.
        let saved = json.replacingOccurrences(
            of: "\"full_attention\"", with: "\"indexed_attention\"")
        let resaved = try JSONDecoder.json5().decode(
            Qwen4MoEConfiguration.self, from: Data(saved.utf8))
        try resaved.validateModelConfiguration()
        XCTAssertEqual(resaved.text.text.layerTypes, layerTypes)
    }

    // MARK: - Python reference

    func testImagePromptMatchesPythonReference() throws {
        // CPU pins IEEE FP32, as the reference does.
        try Device.withDefaultDevice(.cpu) {
            let model = try referenceModel()
            let ids = Qwen4MoEReferenceValues.tokens
            let prefill = Qwen4MoEReferenceValues.prefill

            // Each position before the decoded tokens is the end of its own prefill.
            var rows = try Qwen4MoEReferenceValues.positions.filter { $0 < prefill - 1 }.map {
                try self.prefill(model, length: $0 + 1, cache: try model.newCache(parameters: nil))
            }
            let cache = try model.newCache(parameters: nil)
            rows.append(try self.prefill(model, length: prefill, cache: cache))
            for i in prefill ..< ids.count {
                rows.append(decode(model, token: ids[i], cache: cache))
            }
            try assertMatchesReference(stacked(rows, axis: 1), "prefill and decode")
        }
    }

    func testVisionTowerMatchesPythonReference() throws {
        try Device.withDefaultDevice(.cpu) {
            let configuration = try configuration()
            let model = Qwen4MoE(configuration)
            let weights = try model.sanitize(weights: referenceCheckpoint())
            let tower = Qwen3VLVision.VisionModel(configuration.vision)
            try load(
                tower,
                weights.filter { $0.key.hasPrefix("vision_tower.") }
                    .reduce(into: [:]) {
                        $0[String($1.key.dropFirst("vision_tower.".count))] = $1.value
                    })
            let (features, _) = tower(image.pixels, gridTHW: try XCTUnwrap(image.frames))
            let expected = try XCTUnwrap(Qwen4MoEReferenceValues.outputs["vision"])
            XCTAssertEqual(features.size, expected.count)
            let difference = abs(features - MLXArray(expected, features.shape)).max()
            XCTAssertLessThan(difference.item(Float.self), 1e-4)
        }
    }

    /// A text prefix prefilled first, then the image and the rest, matches one prefill:
    /// the image positions continue from the cache.
    func testWarmImagePromptMatchesCold() throws {
        try Device.withDefaultDevice(.cpu) {
            let model = try referenceModel()
            let length = Qwen4MoEReferenceValues.prefill
            let cold = try prefill(
                model, length: length, cache: try model.newCache(parameters: nil))

            let cache = try model.newCache(parameters: nil)
            eval(model(tokens[0..., ..<2], cache: cache))
            let input = LMInput(text: .init(tokens: tokens[0..., 2 ..< length]), image: image)
            guard
                case .logits(let output) = try model.prepare(
                    input, cache: cache, state: nil, prefill: .init(stepSize: 4))
            else {
                return XCTFail("An image prompt returns logits")
            }
            assertClose(
                output.logits[0..., -1], cold, atol: 1e-4, reducedAtol: 1e-4, "warm image prompt")
        }
    }

    func testMediaTokensWithoutMediaAreRejected() throws {
        let model = Qwen4MoE(try configuration())
        XCTAssertThrowsError(
            try model.prepare(
                LMInput(tokens: tokens[0..., ..<5]), cache: try model.newCache(parameters: nil),
                state: nil, prefill: .init()))
    }

    /// The token iterator takes the processor's `[1, L]` prompts, with and without an
    /// image, and decodes as the model does step by step.
    func testTokenIteratorDecodesProcessorPrompts() throws {
        try Device.withDefaultDevice(.cpu) {
            let model = try referenceModel()
            let parameters = GenerateParameters(maxTokens: 4, temperature: 0)
            for length in [3, Qwen4MoEReferenceValues.prefill] {
                let input = LMInput(
                    text: .init(tokens: tokens[0..., ..<length]), image: length > 3 ? image : nil)
                var iterator = try TokenIterator(input: input, model: model, parameters: parameters)
                var generated: [Int] = []
                while let token = iterator.next() {
                    generated.append(token)
                }

                let cache = try model.newCache(parameters: nil)
                var logits = try prefill(model, length: length, cache: cache)
                var expected: [Int] = []
                for _ in 0 ..< 4 {
                    let token = argMax(logits, axis: -1).item(Int32.self)
                    expected.append(Int(token))
                    logits = decode(model, token: token, cache: cache)
                }
                XCTAssertEqual(generated, expected, "\(length) tokens")
            }
        }
    }

    /// The indexer caches keep the image positions in a saved prompt cache, and text
    /// continues from them after a reload.
    func testPromptCacheKeepsImagePositions() throws {
        try Device.withDefaultDevice(.cpu) {
            let model = try referenceModel()
            let ids = Qwen4MoEReferenceValues.tokens
            let prefill = Qwen4MoEReferenceValues.prefill
            let cache = try model.newCache(parameters: nil)
            _ = try self.prefill(model, length: prefill, cache: cache)

            let directory = FileManager.default.temporaryDirectory
                .appendingPathComponent("qwen4-moe-\(UUID().uuidString)")
            try FileManager.default.createDirectory(
                at: directory, withIntermediateDirectories: true)
            defer { try? FileManager.default.removeItem(at: directory) }
            let url = directory.appendingPathComponent("image.safetensors")
            try savePromptCache(url: url, cache: cache)
            let (restored, _) = try loadPromptCache(url: url)
            XCTAssertEqual((restored[3] as? CacheList)?[1].state.count, 2)

            var expected: [MLXArray] = []
            var actual: [MLXArray] = []
            for i in prefill ..< ids.count {
                expected.append(decode(model, token: ids[i], cache: cache))
                actual.append(decode(model, token: ids[i], cache: restored))
            }
            assertClose(
                stacked(actual), stacked(expected), atol: 1e-5, reducedAtol: 1e-5,
                "restored cache")
        }
    }

    // MARK: - Checkpoints

    /// transformers' `model.visual` with a Conv3d patch embedding and mlx-vlm's
    /// `vision_tower` with its MLX layout load as mlx-lm's Linear does.
    func testVisionCheckpointLayouts() throws {
        let model = Qwen4MoE(try configuration())
        let checkpoint = referenceCheckpoint()
        let expected = try model.sanitize(weights: checkpoint)
        let patch = "model.vision_tower.patch_embed.proj.weight"
        let linear = try XCTUnwrap(checkpoint[patch])
        let conv = linear.reshaped(linear.dim(0), 3, 2, 16, 16)

        func layout(prefix: String, patch value: MLXArray) -> [String: MLXArray] {
            var weights = checkpoint.filter { !$0.key.hasPrefix("model.vision_tower.") }
            for (key, value) in checkpoint where key.hasPrefix("model.vision_tower.") {
                weights[prefix + key.dropFirst("model.vision_tower.".count)] = value
            }
            weights[prefix + "patch_embed.proj.weight"] = value
            return weights
        }
        for (label, weights) in [
            ("transformers", layout(prefix: "model.visual.", patch: conv)),
            ("mlx-vlm", layout(prefix: "vision_tower.", patch: conv.transposed(0, 2, 3, 4, 1))),
        ] {
            let actual = try model.sanitize(weights: weights)
            XCTAssertEqual(Set(actual.keys), Set(expected.keys), label)
            for (key, value) in expected {
                XCTAssertTrue(
                    arrayEqual(try XCTUnwrap(actual[key]), value).item(Bool.self), "\(label) \(key)"
                )
            }
        }
    }

    /// The text model reads the same checkpoint and drops the vision tower.
    func testTextModelLoadsTheImageCheckpoint() throws {
        try Device.withDefaultDevice(.cpu) {
            let configuration = try configuration()
            let text = Qwen4ExpModel(configuration.text)
            let weights = try text.sanitize(weights: referenceCheckpoint())
            XCTAssertFalse(weights.keys.contains { $0.contains("vision") })
            try load(text, weights)

            let model = try referenceModel()
            let prompt = tokens[0..., ..<3]
            assertClose(
                text(prompt, cache: nil),
                model(prompt, cache: try model.newCache(parameters: nil)), atol: 1e-5,
                reducedAtol: 1e-5, "text prompt")
        }
    }

    // MARK: - Decoding speed paths

    /// The reference model with its projections quantized, as published checkpoints are.
    private func quantizedModel() throws -> Qwen4MoE {
        let model = try referenceModel()
        quantizeProjections(model)
        return model
    }

    private func quantizeProjections(_ model: Module) {
        quantize(model: model, groupSize: 32, bits: 4) { path, module in
            guard module is Quantizable, !path.hasPrefix("vision_tower"),
                let weight = module.parameters().flattened().first(where: { $0.0 == "weight" })
            else { return false }
            return weight.1.dim(-1) % 32 == 0
        }
        eval(model)
    }

    /// In bfloat16, as published checkpoints are, the prepared model matches the plain one
    /// bit for bit: the float32 router copy and the fused projections, in prefill and decode.
    func testPreparedBFloat16ModelMatchesThePlainOne() throws {
        func model() throws -> Qwen4MoE {
            let model = try quantizedModel()
            model.update(
                parameters: model.mapParameters { $0.dtype == .float32 ? $0.asType(.bfloat16) : $0 }
            )
            eval(model)
            return model
        }
        let plain = try model()
        let prepared = try model()
        try prepared.prepare()
        assertBitIdentical(
            try prefillThenDecode(prepared, prefill: 4), try prefillThenDecode(plain, prefill: 4),
            "bfloat16")
    }

    /// A float32 copy of a bfloat16 router gives the logits of the promoted router, at the
    /// released router size, for decode and prefill rows.
    func testFloat32RouterCopyMatchesThePromotedRouter() {
        MLXRandom.seed(11)
        let router = Linear(weight: (MLXRandom.normal([256, 2048]) * 0.02).asType(.bfloat16))
        let copy = Linear(weight: router.weight.asType(.float32))
        for rows in [1, 7, 300] {
            let x = MLXRandom.normal([1, rows, 2048]).asType(.bfloat16).asType(.float32)
            XCTAssertTrue(arrayEqual(copy(x), router(x)).item(Bool.self), "\(rows) rows")
        }
    }

    /// The last prefill chunk projects only the rows the last logits need, in the text
    /// model and in the vision model.
    func testNextTokenLogitsKeepTheLastRowAndTheCache() throws {
        let vlm = try quantizedModel()
        try vlm.prepare()
        let llm = Qwen4ExpModel(
            try JSONDecoder.json5().decode(Qwen4ExpConfiguration.self, from: configurationData))
        try load(llm, try llm.sanitize(weights: referenceCheckpoint()))
        quantizeProjections(llm)
        try llm.prepare()

        let models: [(String, any LanguageModel)] = [("vlm", vlm), ("llm", llm)]
        for (label, model) in models {
            for count in [1, 97, 300, 512, 513] {
                let text = LMInput.Text(
                    tokens: MLXArray((0 ..< count).map { Int32(200 + ($0 * 13 + 7) % 480) })
                        .reshaped(1, count))
                let a = try model.newCache(parameters: nil)
                let b = try model.newCache(parameters: nil)
                let expected = model(text, cache: a, state: nil).logits
                let actual = model.nextTokenLogits(text, cache: b, state: nil).logits
                if (97 ... 512).contains(count) {
                    XCTAssertLessThanOrEqual(actual.dim(1), 96, "\(label) \(count)")
                }
                XCTAssertTrue(
                    arrayEqual(actual[0..., -1, 0...], expected[0..., -1, 0...]).item(Bool.self),
                    "\(label) \(count)")
                let (left, right) = (
                    KVCacheTree.leaves(in: a, includingAuxiliary: true),
                    KVCacheTree.leaves(in: b, includingAuxiliary: true)
                )
                XCTAssertEqual(left.count, right.count)
                for (x, y) in zip(left, right) {
                    XCTAssertEqual(x.cache.state.map(\.dtype), y.cache.state.map(\.dtype))
                    for (u, v) in zip(x.cache.state, y.cache.state) {
                        XCTAssertTrue(
                            arrayEqual(u, v).item(Bool.self), "\(label) \(count) \(x.path)")
                    }
                }
            }
        }
    }

    /// Decoding sampled tokens keeps every cache array in the dtype the prompt gave it.
    func testDecodeKeepsTheCacheDtypes() throws {
        let model = try referenceModel()
        let prompt = MLXArray((0 ..< 9).map { Int32(200 + $0 * 31) })
        let prefilled = try model.newCache(parameters: nil)
        eval(model(prompt.reshaped(1, -1), cache: prefilled))

        var iterator = try TokenIterator(
            input: LMInput(tokens: prompt), model: model,
            parameters: .init(maxTokens: 4, temperature: 0))
        while iterator.next() != nil {}
        func dtypes(_ cache: [KVCache]) -> [[DType]] {
            KVCacheTree.leaves(in: cache, includingAuxiliary: true).map {
                $0.cache.state.map(\.dtype)
            }
        }
        XCTAssertEqual(dtypes(iterator.cache), dtypes(prefilled))
    }

    /// The hyper-connection kernels against the mlx operations they replace, bit for bit.
    func testHyperConnectionKernelsMatchTheOperations() throws {
        guard Device.defaultDevice().deviceType == .gpu else {
            throw XCTSkip("The hyper-connection kernels need a Metal GPU")
        }
        let (streams, d, lowrank) = (4, 256, 64)
        for dtype in [DType.bfloat16, .float16] {
            for groupSize in [32, 64] {
                MLXRandom.seed(UInt64(groupSize))
                let down = Linear(streams * d, lowrank + streams, bias: false)
                let up = Linear(lowrank, streams * d, bias: false)
                for linear in [down, up] {
                    linear.update(parameters: linear.mapParameters { $0.asType(dtype) })
                }
                let quantizedDown = QuantizedLinear(down, groupSize: groupSize, bits: 4)
                let quantizedUp = QuantizedLinear(up, groupSize: groupSize, bits: 4)
                let normWeight = (MLXRandom.uniform(low: 0.5, high: 1.5, [streams * d])).asType(
                    dtype)
                for (rows, scale): (Int, Float) in [(1, 0.05), (1, 1), (1, 40), (3, 1), (8, 2)] {
                    let hyper = (MLXRandom.normal([1, rows, streams * d]) * scale).asType(dtype)
                    XCTAssertTrue(
                        qwen4ExpSupportsHyperConnection(
                            hyper, normWeight: normWeight, down: quantizedDown, up: quantizedUp,
                            streams: streams, lowrank: lowrank))
                    let (mixed, projected) = qwen4ExpHyperConnection(
                        hyper, normWeight: normWeight, eps: 1e-6, down: quantizedDown,
                        up: quantizedUp, streams: streams, lowrank: lowrank)

                    let grouped = hyper.reshaped(1, rows, streams, d)
                    let normed =
                        MLXFast.rmsNorm(grouped, weight: .mlxNone, eps: 1e-6).reshaped(
                            1, rows, streams * d) * normWeight
                    let expectedDown = quantizedDown(normed)
                    let gate = silu(expectedDown[.ellipsis, ..<lowrank] / Float(streams))
                    let expectedMixed =
                        (sigmoid(quantizedUp(gate)).reshaped(1, rows, streams, d)
                        * normed.reshaped(1, rows, streams, d)).mean(axis: -2)
                    let label = "\(dtype) group \(groupSize) rows \(rows) scale \(scale)"
                    XCTAssertTrue(
                        arrayEqual(projected.reshaped(-1), expectedDown.reshaped(-1)).item(
                            Bool.self), label)
                    XCTAssertTrue(
                        arrayEqual(mixed.reshaped(-1), expectedMixed.reshaped(-1)).item(Bool.self),
                        label)
                }
            }
        }
    }

    /// The Gated DeltaNet kernel against the mlx operations it replaces, bit for bit: the
    /// output and both states, for one token and for a verify step with its checkpoint.
    func testGatedDeltaNetKernelMatchesTheOperations() throws {
        guard Device.defaultDevice().deviceType == .gpu else {
            throw XCTSkip("The Gated DeltaNet kernel needs a Metal GPU")
        }
        let (keyHeads, valueHeads, dim, kernelSize) = (16, 32, 128, 4)
        let channels = 2 * keyHeads * dim + valueHeads * dim
        for dtype in [DType.bfloat16, .float16] {
            for (tokens, split, scale): (Int, Int?, Float) in [
                (1, nil, 0.3), (1, nil, 3), (2, 1, 1), (5, 3, 2), (8, nil, 1),
            ] {
                MLXRandom.seed(7)
                func random(_ shape: [Int], _ s: Float = 1) -> MLXArray {
                    (MLXRandom.normal(shape) * s).asType(dtype)
                }
                let qkv = random([1, tokens, channels], scale)
                let z = random([1, tokens, valueHeads * dim], scale)
                let b = random([1, tokens, valueHeads], scale)
                let a = random([1, tokens, valueHeads], scale)
                let convState = random([1, kernelSize - 1, channels], scale)
                let convWeight = random([channels, kernelSize, 1], 0.5)
                let aLog = random([valueHeads], 0.5)
                let dtBias = random([valueHeads], 0.5)
                let normWeight = random([dim], 0.2) + 1
                let state = MLXRandom.normal([1, valueHeads, dim, dim]) * 0.1
                XCTAssertTrue(
                    qwen4ExpSupportsGatedDeltaNet(
                        qkv: qkv, convState: convState, state: state, convWeight: convWeight,
                        parameters: [z, b, a, aLog, dtBias, normWeight], keyHeads: keyHeads,
                        valueHeads: valueHeads, keyHeadDim: dim, valueHeadDim: dim,
                        sigmoidGate: true))
                let fused = qwen4ExpGatedDeltaNet(
                    qkv: qkv, z: z, b: b, a: a, convState: convState, convWeight: convWeight,
                    aLog: aLog, dtBias: dtBias, state: state, normWeight: normWeight,
                    keyHeads: keyHeads, valueHeads: valueHeads, keyHeadDim: dim,
                    valueHeadDim: dim, normEps: 1e-6, checkpointAfter: split)

                let convInput = concatenated([convState, qkv], axis: 1)
                let convOut = silu(conv1d(convInput, convWeight, groups: channels))
                let parts = MLX.split(
                    convOut, indices: [keyHeads * dim, 2 * keyHeads * dim], axis: -1)
                let invScale = pow(Float(dim), -0.5)
                let eps = 1e-6 * invScale * invScale
                let q =
                    MLXArray(invScale * invScale).asType(dtype)
                    * MLXFast.rmsNorm(
                        parts[0].reshaped(1, tokens, keyHeads, dim), weight: .mlxNone, eps: eps)
                let k =
                    MLXArray(invScale).asType(dtype)
                    * MLXFast.rmsNorm(
                        parts[1].reshaped(1, tokens, keyHeads, dim), weight: .mlxNone, eps: eps)
                let v = parts[2].reshaped(1, tokens, valueHeads, dim)
                let (out, expectedState) = gatedDeltaUpdate(
                    q: q, k: k, v: v, a: a, b: b, aLog: aLog, dtBias: dtBias, state: state)
                let normed = MLXFast.rmsNorm(out, weight: normWeight, eps: 1e-6)
                let expected =
                    (normed * sigmoid(z.reshaped(1, tokens, valueHeads, dim).asType(.float32)))
                    .asType(dtype)

                let label = "\(dtype) \(tokens) tokens scale \(scale)"
                XCTAssertGreaterThan(abs(fused.y).max().item(Float.self), 0, label)
                XCTAssertTrue(
                    arrayEqual(fused.y.reshaped(-1), expected.reshaped(-1)).item(Bool.self), label)
                XCTAssertTrue(
                    arrayEqual(fused.convState, convInput[0..., tokens...]).item(Bool.self), label)
                XCTAssertTrue(arrayEqual(fused.state, expectedState).item(Bool.self), label)
                if let split {
                    let (_, checkpointState) = gatedDeltaUpdate(
                        q: q[0..., ..<split], k: k[0..., ..<split], v: v[0..., ..<split],
                        a: a[0..., ..<split], b: b[0..., ..<split], aLog: aLog, dtBias: dtBias,
                        state: state)
                    let checkpoint = try XCTUnwrap(fused.checkpoint, label)
                    XCTAssertTrue(
                        arrayEqual(
                            checkpoint.0, convInput[0..., split ..< (split + kernelSize - 1)]
                        )
                        .item(Bool.self), label)
                    XCTAssertTrue(
                        arrayEqual(checkpoint.1, checkpointState).item(Bool.self), label)
                } else {
                    XCTAssertNil(fused.checkpoint, label)
                }
            }
        }
    }

    /// The MoE combine kernel against the softmax, unsort, weighted sum and shared gate it
    /// replaces, eager and compiled as the model runs them, bit for bit.
    func testMoECombineKernelMatchesTheOperations() throws {
        guard Device.defaultDevice().deviceType == .gpu else {
            throw XCTSkip("The MoE combine kernel needs a Metal GPU")
        }
        let combine = compile(shapeless: true) {
            (routed: MLXArray, weights: MLXArray, sharedGate: MLXArray, shared: MLXArray) in
            (routed * weights).sum(axis: -2).asType(shared.dtype) + sigmoid(sharedGate) * shared
        }
        // The model's compiled hyper-connection inject, for 4 streams.
        let injectStreams = compile(shapeless: true) {
            (hyper: MLXArray, x: MLXArray, inject: MLXArray) in
            hyper + x * (2 * sigmoid(inject / Float(4)))
        }
        let hidden = 512
        for (dtype, tokens, k, sorts) in [
            (DType.bfloat16, 300, 8, true), (.float16, 300, 8, true), (.bfloat16, 1, 8, false),
            (.bfloat16, 7, 4, true),
        ] {
            MLXRandom.seed(5)
            let sorted = (MLXRandom.normal([tokens * k, 1, hidden]) * 4).asType(dtype)
            let inverse =
                sorts
                ? MLXRandom.permutation(tokens * k).asType(.uint32)
                : MLXArray.arange(0, tokens * k, dtype: .uint32)
            let logits = MLXRandom.normal([1, tokens, k]) * 3
            let sharedGate = MLXRandom.normal([1, tokens, 1]).asType(dtype)
            let shared = MLXRandom.normal([1, tokens, hidden]).asType(dtype)
            XCTAssertTrue(
                qwen4ExpSupportsMoECombine(
                    sorted: sorted, inverseOrder: inverse, logits: logits,
                    sharedGate: sharedGate, shared: shared))
            let fused = qwen4ExpMoECombine(
                sorted: sorted, inverseOrder: inverse, logits: logits, sharedGate: sharedGate,
                shared: shared)

            let routed = scatterUnsort(x: sorted, invOrder: inverse, shape: [1, tokens, k])
                .squeezed(axis: -2)
            let w = expandedDimensions(softmax(logits, axis: -1), axis: -1)
            let eager =
                (routed * w).sum(axis: -2).asType(dtype) + sigmoid(sharedGate) * shared
            let label = "\(dtype) \(tokens)x\(k)"
            XCTAssertTrue(arrayEqual(fused, eager).item(Bool.self), "\(label) eager")
            XCTAssertTrue(
                arrayEqual(fused, combine(routed, w, sharedGate, shared)).item(Bool.self),
                "\(label) compiled")

            // Injected into 4 hyper-connection streams.
            let streams = 4
            let hyper = MLXRandom.normal([1, tokens, streams * hidden]).asType(dtype)
            let inject = (MLXRandom.normal([1, tokens, streams]) * 3).asType(dtype)
            XCTAssertTrue(
                qwen4ExpSupportsMoECombineInject(
                    shared: shared, hyper: hyper, inject: inject, streams: streams))
            let injected = qwen4ExpMoECombine(
                sorted: sorted, inverseOrder: inverse, logits: logits, sharedGate: sharedGate,
                shared: shared, residual: (hyper, inject, streams))
            let expected = injectStreams(
                hyper.reshaped(1, tokens, streams, hidden), expandedDimensions(eager, axis: -2),
                expandedDimensions(inject, axis: -1)
            ).reshaped(1, tokens, streams * hidden)
            XCTAssertTrue(arrayEqual(injected, expected).item(Bool.self), "\(label) injected")
        }
    }

    // MARK: - MTP

    private func textModel() throws -> Qwen4ExpModel {
        let model = Qwen4ExpModel(try configuration().text)
        try load(model, try model.sanitize(weights: referenceCheckpoint()))
        return model
    }

    /// A verify step keeps the caches of its first token: rewound by its second token, they
    /// match a step of the first token alone.
    func testVerifyCheckpointRewindsToTheFirstToken() throws {
        let model = try referenceModel()
        let prompt = MLXArray((0 ..< 9).map { Int32(200 + $0 * 31) }).reshaped(1, -1)
        let verified = try model.newCache(parameters: nil)
        eval(model(prompt, cache: verified))
        let single = verified.map { $0.copy() }

        let step = MLXArray([Int32(321), Int32(654)]).reshaped(1, 2)
        var state = LMOutput.State()
        state[mtpEmitFlagKey] = true
        state[mtpCacheCheckpointIndexKey] = 1
        let output = model(LMInput.Text(tokens: step), cache: verified, state: state)
        XCTAssertEqual(output.state?[mtpLastHiddenStatesKey]?.shape, [1, 2, 4 * 64])
        eval(output.logits)
        XCTAssertEqual(rewindSpeculativePromptCache(verified, numTokens: 1), 1)
        eval(model(step[0..., ..<1], cache: single))

        let tolerance = MatmulPrecision.tolerance(float32: 1e-5, reduced: 2e-3)
        let left = KVCacheTree.leaves(in: verified, includingAuxiliary: true)
        let right = KVCacheTree.leaves(in: single, includingAuxiliary: true)
        XCTAssertEqual(left.count, right.count)
        for (x, y) in zip(left, right) {
            XCTAssertEqual(x.cache.offset, y.cache.offset, "\(x.path)")
            XCTAssertEqual(x.cache.state.map(\.shape), y.cache.state.map(\.shape), "\(x.path)")
            for (u, v) in zip(x.cache.state, y.cache.state) {
                XCTAssertTrue(
                    allClose(u, v, rtol: tolerance, atol: tolerance).item(Bool.self), "\(x.path)")
            }
        }
    }

    /// Greedy decoding with MTP writes the tokens plain decoding writes, the drafts rejected
    /// and rewound round after round, for the text and the vision target, and for a prompt
    /// longer than one prefill chunk of the head.
    func testMTPDecodingWritesTheGreedyTokens() throws {
        let targets: [(String, any LanguageModel)] = [
            ("vlm", try referenceModel()), ("llm", try textModel()),
        ]
        let parameters = GenerateParameters(maxTokens: 16, temperature: 0)
        for length in [9, 600] {
            let prompt = MLXArray((0 ..< length).map { Int32(200 + $0 * 31 % 9000) })
            for (target, model) in targets {
                let label = "\(target), \(length) tokens"
                MLXRandom.seed(9)
                let drafter = Qwen4ExpMTPDraftModel(try configuration().text)
                eval(drafter)

                var plain = try TokenIterator(
                    input: LMInput(tokens: prompt), model: model, parameters: parameters)
                var expected = [Int]()
                while let token = plain.next() { expected.append(token) }

                var speculative = try MTPSpeculativeTokenIterator(
                    input: LMInput(tokens: prompt), mainModel: model, drafter: drafter,
                    parameters: parameters, blockSize: 2)
                var tokens = [Int]()
                while let token = speculative.next() { tokens.append(token) }

                XCTAssertEqual(tokens, expected, label)
                XCTAssertGreaterThan(speculative.proposedDraftTokens, 0, label)
                XCTAssertNil(speculative.passthroughReason, label)
            }
        }
    }

    /// A drafter's prompt prefill in chunks gives the streams of every row and the logits of
    /// the last row of one forward, for the text and the vision target.
    func testDrafterPrefillCollectsTheStreamsOfEveryChunk() throws {
        let targets: [(String, any LanguageModel)] = [
            ("vlm", try referenceModel()), ("llm", try textModel()),
        ]
        let prompt = MLXArray((0 ..< 11).map { Int32(200 + $0 * 31) })
        var state = LMOutput.State()
        state[mtpEmitFlagKey] = true
        let tolerance = MatmulPrecision.tolerance(float32: 1e-5, reduced: 2e-3)
        for (label, model) in targets {
            func prefill(_ parameters: PrefillParameters) throws -> LMOutput? {
                let cache = try model.newCache(parameters: nil)
                let result = try model.prepare(
                    LMInput(tokens: prompt), cache: cache, state: state, prefill: parameters)
                guard case .logits(let output) = result else { return nil }
                return output
            }
            let whole = try XCTUnwrap(prefill(PrefillParameters(chunking: .unchunked)), label)
            let chunked = try XCTUnwrap(prefill(PrefillParameters(stepSize: 4)), label)
            XCTAssertEqual(whole.logits.shape, [1, 1, 10000], label)
            XCTAssertEqual(chunked.logits.shape, whole.logits.shape, label)
            let streams = [whole, chunked].compactMap { $0.state?[mtpLastHiddenStatesKey] }
            XCTAssertEqual(streams.map(\.shape), [[1, 11, 4 * 64], [1, 11, 4 * 64]], label)
            XCTAssertTrue(
                allClose(chunked.logits, whole.logits, rtol: tolerance, atol: tolerance)
                    .item(Bool.self), label)
            XCTAssertTrue(
                allClose(streams[1], streams[0], rtol: tolerance, atol: tolerance)
                    .item(Bool.self), label)
        }
    }

    /// MTP decoding keeps the caller's prefill chunks and writes the greedy tokens.
    func testMTPDecodingKeepsThePrefillChunks() throws {
        final class ProgressLog: @unchecked Sendable {
            var processed = [Int]()
        }
        let targets: [(String, any LanguageModel)] = [
            ("vlm", try referenceModel()), ("llm", try textModel()),
        ]
        let prompt = LMInput(tokens: MLXArray((0 ..< 10).map { Int32(200 + $0 * 31) }))
        for (label, model) in targets {
            XCTAssertEqual(
                (model as? any MTPChunkedPromptPrefillModel)?.supportsChunkedPromptPrefill, true,
                label)
            MLXRandom.seed(9)
            let drafter = Qwen4ExpMTPDraftModel(try configuration().text)
            eval(drafter)
            let log = ProgressLog()
            var parameters = GenerateParameters(maxTokens: 12, temperature: 0)
            parameters.prefill = PrefillParameters(
                stepSize: 4, progress: { processed, _ in log.processed.append(processed) })

            var plain = try TokenIterator(input: prompt, model: model, parameters: parameters)
            let expected = Array(AnyIterator { plain.next() })

            log.processed.removeAll()
            var speculative = try MTPSpeculativeTokenIterator(
                input: prompt, mainModel: model, drafter: drafter, parameters: parameters,
                blockSize: 2)
            let tokens = Array(AnyIterator { speculative.next() })

            XCTAssertEqual(log.processed, [3, 6, 9, 10], label)
            XCTAssertEqual(tokens, expected, label)
            XCTAssertNil(speculative.passthroughReason, label)
            XCTAssertGreaterThan(speculative.proposedDraftTokens, 0, label)
        }
    }

    /// A masked prompt, which the streams path does not take, prefills in one forward for an
    /// MTP drafter, so the drafter still reads the streams of every row.
    func testMaskedMTPPromptPrefillsInOneForward() throws {
        let targets: [(String, any LanguageModel)] = [
            ("vlm", try referenceModel()), ("llm", try textModel()),
        ]
        let tokens = MLXArray((0 ..< 11).map { Int32(200 + $0 * 31) })
        let mask = MLXArray([0] + Array(repeating: Int32(1), count: 10))
        var state = LMOutput.State()
        state[mtpEmitFlagKey] = true
        for (label, model) in targets {
            let result = try model.prepare(
                LMInput(text: .init(tokens: tokens, mask: mask)),
                cache: try model.newCache(parameters: nil), state: state,
                prefill: PrefillParameters(stepSize: 4))
            guard case .tokens(let remaining) = result else {
                return XCTFail("\(label): expected the prompt back")
            }
            XCTAssertEqual(remaining.tokens.size, 11, label)
        }
    }

    /// Each registry creates its drafter for a Qwen4 MoE checkpoint.
    func testDraftersRegisterForQwen4Checkpoints() async throws {
        let shared = try await MTPDrafterTypeRegistry.shared.createModel(
            configuration: configurationData, modelType: "qwen4_moe")
        XCTAssertTrue(shared is Qwen4ExpMTPDraftModel)
        let vision = try await MTPDrafterTypeRegistry.visionLanguage.createModel(
            configuration: configurationData, modelType: "qwen4_moe")
        XCTAssertTrue(vision is Qwen4MoEMTPDraftModel)
    }

    /// A head checkpoint keeps the head's tensors, its zero-centred norms as `1 + w` unless
    /// converted, and refuses the transformers expert layout.
    func testMTPCheckpointKeepsTheHeadWithItsNorms() throws {
        let drafter = Qwen4ExpMTPDraftModel(try configuration().text)
        let weights = [
            "language_model.mtp.pre_fc_norm_hidden.weight": MLXArray.zeros([4]),
            "mtp.layers.0.self_attn.q_norm.weight": MLXArray.zeros([4]),
            "mtp.fc_hidden.weight": MLXArray.ones([4]),
            "language_model.model.layers.0.mlp.gate.weight": MLXArray.ones([4]),
            "lm_head.weight": MLXArray.ones([4]),
        ]
        let raw = try drafter.prepareCheckpoint(.init(weights: weights)).weights
        XCTAssertEqual(
            Set(raw.keys),
            [
                "mtp.pre_fc_norm_hidden.weight", "mtp.layers.0.self_attn.q_norm.weight",
                "mtp.fc_hidden.weight",
            ])
        XCTAssertEqual(raw["mtp.pre_fc_norm_hidden.weight"]?.asArray(Float.self), [1, 1, 1, 1])
        XCTAssertEqual(raw["mtp.fc_hidden.weight"]?.asArray(Float.self), [1, 1, 1, 1])

        let converted = try drafter.prepareCheckpoint(
            .init(weights: weights, metadata: drafter.modelConversionMetadata)
        ).weights
        XCTAssertEqual(
            converted["mtp.layers.0.self_attn.q_norm.weight"]?.asArray(Float.self), [0, 0, 0, 0])

        XCTAssertThrowsError(
            try drafter.prepareCheckpoint(
                .init(weights: ["mtp.layers.0.mlp.experts.gate_up_proj": MLXArray.ones([4])])))
    }

    /// Logits of a prefill, then of decoding the rest of `tokens` one at a time.
    private func prefillThenDecode(_ model: Qwen4MoE, prefill: Int) throws -> [MLXArray] {
        let cache = try model.newCache(parameters: nil)
        var logits = [model(tokens[0..., ..<prefill], cache: cache)]
        for i in prefill ..< tokens.dim(1) {
            logits.append(model(tokens[0..., i ..< (i + 1)], cache: cache))
        }
        return logits
    }

    private func assertBitIdentical(
        _ actual: [MLXArray], _ expected: [MLXArray], _ label: String,
        file: StaticString = #filePath, line: UInt = #line
    ) {
        XCTAssertEqual(actual.count, expected.count, label, file: file, line: line)
        for (step, (a, e)) in zip(actual, expected).enumerated() {
            XCTAssertTrue(
                arrayEqual(a, e).item(Bool.self), "\(label), step \(step)", file: file,
                line: line)
        }
    }

    /// Decoding reads the projections of one input as one matmul, and compiled traces merge
    /// the elementwise steps. Both match the plain model bit for bit, past the indexer budget.
    func testFusedProjectionsDecodeBitIdentically() throws {
        let plain = try quantizedModel()
        let fused = try quantizedModel()
        try fused.prepare()
        // GDN, attention and PLE input projections, shared expert in every layer.
        XCTAssertEqual(fused.model.fusedProjectionCount, 3 + 1 + 2 + 4)
        let expected = try prefillThenDecode(plain, prefill: 4)
        assertBitIdentical(try prefillThenDecode(fused, prefill: 4), expected, "fused")

        // Updating a fused weight turns its fusion off; preparing again restores it.
        for scales in [
            "model.layers.0.linear_attn.in_proj_z.scales",
            "model.layers.0.ple.key_proj.scales",
        ] {
            let parameters = Dictionary(uniqueKeysWithValues: plain.parameters().flattened())
            let update = ModuleParameters.unflattened([scales: parameters[scales]! * 2])
            try plain.update(parameters: update, verify: [])
            try fused.update(parameters: update, verify: [])
            XCTAssertEqual(fused.model.fusedProjectionCount, 9, scales)
            let updated = try prefillThenDecode(plain, prefill: 4)
            XCTAssertFalse(arrayEqual(updated[1], expected[1]).item(Bool.self), scales)
            assertBitIdentical(
                try prefillThenDecode(fused, prefill: 4), updated, "updated \(scales)")
            try fused.prepare()
            XCTAssertEqual(fused.model.fusedProjectionCount, 10, scales)
            assertBitIdentical(
                try prefillThenDecode(fused, prefill: 4), updated, "prepared \(scales)")
        }
    }

    /// The PLE n-gram lookup kernel against the unfused hash, EOS clamping and quantized
    /// embeddings, bit for bit across decode steps and EOS resets.
    func testPLELookupKernelMatchesTheOperations() throws {
        guard Device.defaultDevice().deviceType == .gpu else {
            throw XCTSkip("The PLE lookup kernel needs a Metal GPU")
        }
        let eos = 7
        let sequence: [Int32] = [19, 42, 7, 55, 61, 7, 7, 88, 0, 103]
        for dtype in [DType.bfloat16, .float16] {
            for (headsPerNgram, headDim, groupSize) in [(2, 32, 32), (8, 128, 64)] {
                let ngramSize = 3
                let ngramHeads = (ngramSize - 1) * headsPerNgram
                let sizes = (0 ..< ngramHeads).map { 251 + $0 * 12 }
                MLXRandom.seed(UInt64(headDim + groupSize))
                let tables: [Embedding] = sizes.map { rows in
                    let e = Embedding(embeddingCount: rows, dimensions: headDim)
                    e.update(parameters: e.mapParameters { $0.asType(dtype) })
                    return QuantizedEmbedding(e, groupSize: groupSize, bits: 4)
                }
                let mults = MLXArray([Int64(1_000_003), 2_000_033, 3_000_017])
                let sizesArray = MLXArray(sizes.map(Int64.init))

                for idDType in [DType.int32, .int64] {
                    var fusedXor: MLXArray?
                    var refXor: MLXArray?
                    for (step, rawToken) in sequence.enumerated() {
                        let ids = MLXArray([rawToken]).reshaped(1, 1).asType(idDType)
                        XCTAssertTrue(
                            qwen4ExpSupportsPLELookup(
                                ids: ids, previousXor: fusedXor, tables: tables,
                                headVocabSizes: sizes, ngramSize: ngramSize,
                                headsPerNgram: headsPerNgram))
                        let fused = qwen4ExpPLELookup(
                            ids: ids, previousXor: fusedXor, multipliers: mults,
                            sizes: sizesArray, tables: tables, ngramSize: ngramSize,
                            headsPerNgram: headsPerNgram, eosTokenId: eos)
                        fusedXor = fused.newXor

                        let ids32 = ids.asType(.int32)
                        let prev =
                            refXor.map { $0 ^ eos }
                            ?? MLXArray.full(
                                [1, ngramSize - 1], values: MLXArray(eos), dtype: .int32)
                        let history = concatenated([prev, ids32], axis: 1)
                        let nextXor = contiguous(history[0..., 1...]) ^ eos
                        refXor = nextXor

                        let h64 = history.asType(.int64)
                        let t0 = h64[0..., 2 ..< 3]
                        let t1 = h64[0..., 1 ..< 2]
                        let t2 = MLX.where(t1 .== eos, MLXArray(Int64(eos)), h64[0..., 0 ..< 1])
                        let m1 = (t0 * mults[0]) ^ (t1 * mults[1])
                        let m2 = m1 ^ (t2 * mults[2])
                        let hashed = concatenated(
                            [
                                m1[.ellipsis, .newAxis] % sizesArray[0 ..< headsPerNgram],
                                m2[.ellipsis, .newAxis] % sizesArray[headsPerNgram...],
                            ],
                            axis: -1)
                        let expected = concatenated(
                            tables.enumerated().map { h, table in table(hashed[.ellipsis, h]) },
                            axis: -1)

                        let label = "\(dtype) heads \(ngramHeads) \(idDType) step \(step)"
                        XCTAssertTrue(arrayEqual(fused.newXor, nextXor).item(Bool.self), label)
                        XCTAssertTrue(arrayEqual(fused.embedding, expected).item(Bool.self), label)
                    }
                }
            }
        }
    }

    /// The PLE gate-and-conv decode kernel against the norms, T-precision dot product,
    /// signed-sqrt gate, dilated conv1d and residuals it replaces, bit for bit across steps.
    func testPLEGateConvKernelMatchesTheOperations() throws {
        guard Device.defaultDevice().deviceType == .gpu else {
            throw XCTSkip("The PLE gate-conv kernel needs a Metal GPU")
        }
        let (streams, kernelSize, dilation) = (4, 4, 3)
        let stateLength = (kernelSize - 1) * dilation
        for dtype in [DType.bfloat16, .float16] {
            for dimensions in [64, 256, 1024, 2048, 4096] {
                let width = streams * dimensions
                MLXRandom.seed(UInt64(dimensions))
                func random(_ shape: [Int], _ s: Float = 1) -> MLXArray {
                    (MLXRandom.normal(shape) * s).asType(dtype)
                }
                let convWeight = random([width, kernelSize, 1], 0.4)
                let nkWeight = random([width], 0.2) + 1
                let nqWeight = random([width], 0.2) + 1
                let ncWeight = random([width], 0.2) + 1

                for scale: Float in [0.0002, 0.5, 4] {
                    var fusedState: MLXArray?
                    var refState: MLXArray?
                    for step in 0 ..< (stateLength + 3) {
                        let hidden = random([1, 1, width], scale)
                        let key =
                            step == 1
                            ? MLXArray.zeros([1, 1, width], dtype: dtype)
                            : random([1, 1, width], scale)
                        let value = random([1, 1, dimensions], scale)
                        XCTAssertTrue(
                            qwen4ExpSupportsPLEGateConvDecode(
                                hidden: hidden, key: key, value: value, convState: fusedState,
                                convWeight: convWeight,
                                normWeights: [nkWeight, nqWeight, ncWeight], streams: streams,
                                dimensions: dimensions, dilation: dilation))
                        let fused = qwen4ExpPLEGateConvDecode(
                            hidden: hidden, key: key, value: value, convState: fusedState,
                            convWeight: convWeight, normKeyWeight: nkWeight,
                            normQueryWeight: nqWeight, normConvWeight: ncWeight,
                            streams: streams, dimensions: dimensions, dilation: dilation,
                            normEps: 1e-6)
                        fusedState = fused.convState

                        func groupNorm(_ x: MLXArray, _ w: MLXArray) -> MLXArray {
                            let g = x.reshaped(1, 1, streams, dimensions)
                            return
                                (MLXFast.rmsNorm(g, weight: .mlxNone, eps: 1e-6)
                                .reshaped(1, 1, width) * w)
                        }
                        let nk = groupNorm(key, nkWeight).reshaped(1, 1, streams, dimensions)
                        let nq = groupNorm(hidden, nqWeight).reshaped(1, 1, streams, dimensions)
                        var gate =
                            (nk * nq).sum(axis: -1, keepDims: true) / Float(dimensions).squareRoot()
                        gate = sqrt(maximum(abs(gate), Float(1e-6))) * sign(gate)
                        let gated = (sigmoid(gate) * value[.ellipsis, .newAxis, 0...])
                            .reshaped(1, 1, width)
                        let nc = groupNorm(gated, ncWeight)
                        let prev =
                            refState ?? MLXArray.zeros([1, stateLength, width], dtype: dtype)
                        let full = concatenated([prev, nc], axis: 1)
                        let nextState = contiguous(full[0..., 1...])
                        refState = nextState
                        let convOut = silu(
                            conv1d(full, convWeight, dilation: dilation, groups: width))
                        let expected = hidden + (gated + convOut)

                        let label = "\(dtype) d=\(dimensions) scale=\(scale) step=\(step)"
                        XCTAssertTrue(
                            arrayEqual(fused.convState, nextState).item(Bool.self), label)
                        XCTAssertTrue(arrayEqual(fused.out, expected).item(Bool.self), label)
                    }
                }
            }
        }
    }

    /// Prepared bfloat16 and float16 models decode bit-for-bit with plain models across
    /// multiple PLE decode steps, EOS resets and MTP checkpoint rewinds.
    func testPreparedModelsKeepPLEStatesAcrossEOS() throws {
        let sequence: [Int32] = [12, 25, 1, 33, 41, 1, 1, 52, 63, 74, 85, 96]
        for dtype in [DType.bfloat16, .float16] {
            func makeModel() throws -> Qwen4MoE {
                let model = try quantizedModel()
                model.update(
                    parameters: model.mapParameters {
                        $0.dtype == .float32 ? $0.asType(dtype) : $0
                    })
                eval(model)
                return model
            }
            let plain = try makeModel()
            let prepared = try makeModel()
            try prepared.prepare()
            let plainCache = try plain.newCache(parameters: nil)
            let preparedCache = try prepared.newCache(parameters: nil)

            let prompt = MLXArray(sequence[..<3]).reshaped(1, 3)
            XCTAssertTrue(
                arrayEqual(prepared(prompt, cache: preparedCache), plain(prompt, cache: plainCache))
                    .item(Bool.self), "\(dtype) prefill")

            for (step, token) in sequence[3...].enumerated() {
                let input = MLXArray([token]).reshaped(1, 1)
                let a = prepared(input, cache: preparedCache)
                // `lengths = [1]` keeps every token valid while bypassing all single-token
                // decode traces and PLE Metal kernels, testing the fused path against eager.
                for c in plainCache { c.prepare(lengths: MLXArray([Int32(1)])) }
                let b = plain(input, cache: plainCache)
                for c in plainCache { c.finalize() }
                XCTAssertTrue(arrayEqual(a, b).item(Bool.self), "\(dtype) step \(step)")
                for layer in [0, 1] {
                    let ca = try XCTUnwrap(preparedCache[layer] as? ArraysCache)
                    let cb = try XCTUnwrap(plainCache[layer] as? ArraysCache)
                    for slot in [2, 3] {
                        XCTAssertTrue(
                            arrayEqual(try XCTUnwrap(ca[slot]), try XCTUnwrap(cb[slot]))
                                .item(Bool.self),
                            "\(dtype) step \(step) layer \(layer) slot \(slot)"
                        )
                    }
                }
            }

            // MTP verify checkpoint + rewind followed by single-token PLE decode.
            let rewoundCache = preparedCache.map { $0.copy() }
            var state = LMOutput.State()
            state[mtpEmitFlagKey] = true
            state[mtpCacheCheckpointIndexKey] = 1
            let verify = MLXArray([Int32(45), Int32(89)]).reshaped(1, 2)
            eval(prepared(LMInput.Text(tokens: verify), cache: rewoundCache, state: state).logits)
            XCTAssertEqual(rewindSpeculativePromptCache(rewoundCache, numTokens: 1), 1)
            eval(prepared(verify[0..., ..<1], cache: preparedCache))
            let followUp = MLXArray([Int32(77)]).reshaped(1, 1)
            XCTAssertTrue(
                arrayEqual(
                    prepared(followUp, cache: rewoundCache),
                    prepared(followUp, cache: preparedCache)
                ).item(Bool.self), "\(dtype) mtp rewind + decode")
        }
    }

    /// The fused sparse attention kernel against softmax attention over the same rows.
    func testSparseAttentionKernelMatchesGatheredAttention() throws {
        let (heads, kvHeads, length, rows, dimensions, picks) = (16, 2, 5, 300, 256, 70)
        guard
            Qwen4ExpSparseAttention.supports(
                heads: heads, kvHeads: kvHeads, dimensions: dimensions, dtype: .bfloat16)
        else {
            throw XCTSkip("The sparse attention kernel needs a Metal GPU")
        }
        MLXRandom.seed(3)
        let queries = MLXRandom.normal([heads, length, dimensions]).asType(.bfloat16)
        let keys = MLXRandom.normal([kvHeads, rows, dimensions]).asType(.bfloat16)
        let values = MLXRandom.normal([kvHeads, rows, dimensions]).asType(.bfloat16)
        var indices = MLXRandom.randInt(0 ..< rows, [length, picks]).asType(.int32)
        // Skipped entries: negative, or past the rows.
        indices = MLX.where(
            MLXArray.arange(0, picks, dtype: .int32) % 7 .== 3, MLXArray(Int32(-1)), indices)
        indices[0..., 5] = MLXArray(Int32(rows + 4))
        let scale = 1 / Float(dimensions).squareRoot()

        let actual = Qwen4ExpSparseAttention.attention(
            queries: queries, keys: keys, values: values, indices: indices, scale: scale)

        let valid = (indices .>= 0) .&& (indices .< rows)
        let rowsRead = expandedDimensions(MLX.where(valid, indices, 0), axis: -1)
        let group = heads / kvHeads
        let expected = concatenated(
            (0 ..< kvHeads).map { g -> MLXArray in
                let k = takeAlong(expandedDimensions(keys[g], axis: 0), rowsRead, axis: 1)
                let v = takeAlong(expandedDimensions(values[g], axis: 0), rowsRead, axis: 1)
                let q = queries[(g * group) ..< ((g + 1) * group)].asType(.float32)
                var scores =
                    (expandedDimensions(q, axis: 2)
                    * expandedDimensions(k.asType(.float32), axis: 0)).sum(axis: -1)
                    * scale
                scores = MLX.where(valid, scores, MLXArray(-Float.infinity))
                let p = softmax(scores, axis: -1)
                return
                    (expandedDimensions(p, axis: -1)
                    * expandedDimensions(v.asType(.float32), axis: 0)).sum(axis: -2)
            }, axis: 0)
        let difference = abs(actual.asType(.float32) - expected).max().item(Float.self)
        XCTAssertLessThan(difference, 2e-2)
    }

    /// The QSA indexer scoring and selection kernels against the float32 matmul, relu, head sum,
    /// visibility mask and block expansion they replace, for decode and MTP verify steps.
    func testQSAIndexerKernelsMatchTheOperations() throws {
        guard Device.defaultDevice().deviceType == .gpu else {
            throw XCTSkip("The QSA indexer kernels need a Metal GPU")
        }
        for dtype in [DType.bfloat16, .float16] {
            for (heads, rows, dim, blocks, offset, topK, ratio, kvLength, scale) in [
                (4, 1, 128, 513, 2051, 512, 4, 2052, Float(1.5)),
                (4, 1, 128, 2048, 8179, 512, 4, 8180, Float(0.05)),
                (4, 1, 128, 8192, 32767, 512, 4, 32771, Float(12.0)),
                (4, 5, 128, 515, 2052, 512, 4, 2061, Float(1.5)),
                (2, 1, 16, 7, 23, 2, 4, 25, Float(1.5)),
                (2, 3, 16, 7, 22, 2, 4, 29, Float(1.5)),
                (8, 2, 128, 520, 2075, 512, 4, 2081, Float(0.8)),
            ] {
                MLXRandom.seed(UInt64(blocks + heads * 17 + rows))
                let queries = (MLXRandom.normal([1, heads, rows, dim]) * scale).asType(dtype)
                let backing = (MLXRandom.normal([1, blocks + 25, dim]) * scale).asType(dtype)
                let pooled = backing[0..., ..<blocks, 0...]
                XCTAssertTrue(
                    qwen4ExpSupportsQSAIndexerScores(
                        queries: queries, pooled: pooled, heads: heads, headDim: dim))

                let fusedScores = qwen4ExpQSAIndexerScores(
                    queries: queries, pooled: pooled, offset: offset, ratio: ratio)

                let blockKeys = expandedDimensions(pooled.asType(.float32), axis: 1)
                    .swappedAxes(-1, -2)
                var expectedScores = matmul(queries.asType(.float32), blockKeys)
                expectedScores = maximum(expectedScores, 0).sum(axis: 1) / Float(dim).squareRoot()
                let queryPositions =
                    MLXArray(Int32(offset)) + MLXArray.arange(0, rows, dtype: .int32)
                let completeBlocks = floorDivide(maximum(queryPositions + 1, 0), ratio)
                let visible = broadcast(
                    MLXArray.arange(0, blocks, dtype: .int32)
                        .< expandedDimensions(completeBlocks, axis: 1),
                    to: [1, rows, blocks])
                expectedScores = MLX.where(visible, expectedScores, MLXArray(-Float.infinity))

                let label = "\(dtype) \(heads)x\(rows)x\(dim) blocks \(blocks)"
                XCTAssertTrue(
                    arrayEqual(fusedScores .== -Float.infinity, .!visible).item(Bool.self),
                    "\(label) mask")
                if !MatmulPrecision.isReducedFloat32 {
                    XCTAssertTrue(
                        arrayEqual(fusedScores, expectedScores).item(Bool.self), label)
                } else {
                    assertClose(
                        MLX.where(visible, fusedScores, 0),
                        MLX.where(visible, expectedScores, 0),
                        rtol: 1e-3, atol: 0, reducedAtol: 2e-3, label)
                }

                let k = Swift.min(topK, blocks)
                let fusedTop = argPartition(-fusedScores, kth: k - 1, axis: -1)[.ellipsis, ..<k]
                let expectedTop =
                    argPartition(-expectedScores, kth: k - 1, axis: -1)[.ellipsis, ..<k]
                if !MatmulPrecision.isReducedFloat32 {
                    XCTAssertTrue(
                        arrayEqual(fusedTop, expectedTop).item(Bool.self), "\(label) top")
                }

                let selected = qwen4ExpQSAIndexerSelect(
                    top: expectedTop, ratio: ratio, offset: offset, kvLength: kvLength)

                let picked = takeAlong(visible, expectedTop, axis: -1)
                let allBlocks = concatenated(
                    [
                        expectedTop.asType(.int32),
                        broadcast(expandedDimensions(completeBlocks, axis: 1), to: [1, rows, 1]),
                    ],
                    axis: -1)
                let rawTokens =
                    (expandedDimensions(allBlocks, axis: -1) * Int32(ratio)
                    + MLXArray.arange(0, ratio, dtype: .int32)).reshaped(1, rows, -1)
                let queryColumns = expandedDimensions(
                    MLXArray.arange(kvLength - rows, kvLength, dtype: .int32), axis: 1)
                let blockPicked = concatenated(
                    [picked, MLXArray.ones([1, rows, 1], dtype: .bool)], axis: -1)
                let expectedValid =
                    repeated(blockPicked, count: ratio, axis: -1) .&& (rawTokens .<= queryColumns)
                let expectedTokens = minimum(rawTokens, Int32(kvLength - 1))

                XCTAssertTrue(
                    arrayEqual(selected.tokens, expectedTokens).item(Bool.self), "\(label) tokens")
                XCTAssertTrue(
                    arrayEqual(selected.valid, expectedValid).item(Bool.self), "\(label) valid")
            }
        }
    }
}
