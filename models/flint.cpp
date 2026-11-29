#include "../src/models.h"
#include "../src/models_priv.h"
#include "../src/chat_encoders.h"

namespace chatllm::flint
{
    const int MAX_LAYERS = 128;

    struct Config : public BaseConfig
    {
        int num_key_value_heads;
        int head_dim;
        float rope_theta;
        int moe_intermediate_size;
        int shared_expert_intermediate_size;
        int num_experts_per_tok;
        int num_experts;
        int sliding_window;
        int tie_word_embeddings;
        float router_aux_loss_coef;

        int layer_is_swa[MAX_LAYERS];
        int layer_use_rope[MAX_LAYERS];
        int layer_sparse[MAX_LAYERS];
    };

    static HistoryEncoderBracketRole _chat_encoder;

    class Tokenizer : public BaseTokenizer
    {
    public:
        Tokenizer(const BaseConfig &config) : BaseTokenizer::BaseTokenizer(config, &_chat_encoder)
        {
            sys_prompt = "";
            _chat_encoder.auto_add_bos = false;
        }

        size_t load(tokenizer::DataReader *buffer, int n_vocab) override
        {
            tp = new tokenizer::BPEProcessor2(
            {
                "\\p{N}{1,3}",
                "[一-龥ࠀ-一가-퟿]+",
                "[^\\r\\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+",
                "[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+",
                " ?[\\p{P}\\p{S}]+",
                "[\\r\\n]",
                "\\s+(?!\\S)",
                "\\s+"
            });
            size_t size = tp->Load(buffer, n_vocab);
            tp->EnableReturnSpecialToken(true);
            return size;
        }
    };

    class FlintFullAttention : public QKNormedAttention<RMSNormInplace, BaseAttention>
    {
    public:
        typedef QKNormedAttention<RMSNormInplace, BaseAttention> Base;

        FlintFullAttention(InitContext *ctx, int hidden_size, int num_attention_heads, int num_kv_heads,
                           int head_dim, int max_length)
            : Base(ctx, hidden_size, num_attention_heads, num_kv_heads, head_dim, max_length, false, false)
        {
        }
    };

    template <int sliding_window_len>
    class FlintSWAAttention : public QKNormedRoPEAttention<RMSNormInplace, SlidingWindowAttentionImpl<sliding_window_len>>
    {
    public:
        typedef QKNormedRoPEAttention<RMSNormInplace, SlidingWindowAttentionImpl<sliding_window_len>> Base;

        FlintSWAAttention(InitContext *ctx, int hidden_size, int num_attention_heads, int num_kv_heads,
                          int head_dim, int max_length)
            : Base(ctx, hidden_size, num_attention_heads, num_kv_heads, head_dim, max_length, false, false)
        {
        }
    };

    template <int NUM_EXPERTS, int EXPERTS_PER_TOK>
    class FlintSparseMoE : public BaseSparseMLP
    {
    public:
        FlintSparseMoE(InitContext *ctx, int hidden_size, int intermediate_size)
            : BaseSparseMLP(ctx, hidden_size, intermediate_size, NUM_EXPERTS, EXPERTS_PER_TOK,
                            ActFunc::SILU, false)
        {
            norm_topk_prob = true;
            score_func = BaseSparseMLP::ScoreFunc::Sigmoid;
        }
    };

    typedef CombinedMLP<FlintSparseMoE<256, 6>, SiLUMLP> FlintMoEMLP;

    typedef LMBlock1<RMSNorm, FlintFullAttention, RMSNorm, SiLUMLP> FlintDenseFullBlock;
    typedef LMBlock1<RMSNorm, FlintFullAttention, RMSNorm, FlintMoEMLP> FlintSparseFullBlock;

    template <int sliding_window_len>
    using FlintDenseSWABlock = LMBlock1<RMSNorm, FlintSWAAttention<sliding_window_len>, RMSNorm, SiLUMLP>;

    template <int sliding_window_len>
    using FlintSparseSWABlock = LMBlock1<RMSNorm, FlintSWAAttention<sliding_window_len>, RMSNorm, FlintMoEMLP>;

    class AdditionalParams
    {
    public:
        AdditionalParams(int attention_heads)
            : use_sinks(attention_heads)
        {
        }
    private:
        BlockParams::CoreAttentionUseSinks use_sinks;
    };

    class ConditionalGeneration : public BaseModelForConditionalGeneration
    {
    public:
        typedef HeterogeneousModel ModelClass;

        ConditionalGeneration(const Config &config, const RuntimeConfig &runtime_config,
                              ModelType type = ModelType::MODEL_TYPE_FLINT)
            : BaseModelForConditionalGeneration(type, config, runtime_config, 4096 * 4),
              config(config)
        {
            CHATLLM_CHECK(config.sliding_window == 513);
            CHATLLM_CHECK(config.num_experts == 256);
            CHATLLM_CHECK(config.num_experts_per_tok == 6);

            AdditionalParams params(config.num_attention_heads);

            const size_t tensor_ovhd = ggml_tensor_overhead();
            size_t num_tensors = 961;
            const size_t ctx_size = num_tensors * tensor_ovhd;

            w_ctx_.gctx = GGMLContext({.mem_size = ctx_size,
                                       .mem_buffer = nullptr, .no_alloc = true});
            w_ctx_.dtype = config.dtype;

            auto create_layer = [&](InitContext *ctx, int layer_index) -> Block *
            {
                if (config.layer_is_swa[layer_index])
                {
                    CHATLLM_CHECK(config.layer_use_rope[layer_index] != 0);

                    if (config.layer_sparse[layer_index])
                    {
                        auto block = new FlintSparseSWABlock<513>(
                            ctx, config.hidden_size, config.num_attention_heads,
                            config.intermediate_size, config.moe_intermediate_size,
                            config.shared_expert_intermediate_size, config.num_key_value_heads,
                            config.head_dim, config.max_length);
                        block->attention.freq_base = config.rope_theta;
                        return block;
                    }
                    else
                    {
                        auto block = new FlintDenseSWABlock<513>(
                            ctx, config.hidden_size, config.num_attention_heads,
                            config.intermediate_size, config.num_key_value_heads,
                            config.head_dim, config.max_length);
                        block->attention.freq_base = config.rope_theta;
                        return block;
                    }
                }
                else
                {
                    CHATLLM_CHECK(config.layer_use_rope[layer_index] == 0);

                    if (config.layer_sparse[layer_index])
                    {
                        auto block = new FlintSparseFullBlock(
                            ctx, config.hidden_size, config.num_attention_heads,
                            config.intermediate_size, config.moe_intermediate_size,
                            config.shared_expert_intermediate_size, config.num_key_value_heads,
                            config.head_dim, config.max_length);
                        return block;
                    }
                    else
                    {
                        auto block = new FlintDenseFullBlock(
                            ctx, config.hidden_size, config.num_attention_heads,
                            config.intermediate_size, config.num_key_value_heads,
                            config.head_dim, config.max_length);
                        return block;
                    }
                }
            };

            transformer = new HeterogeneousModel(&w_ctx_, config.num_hidden_layers, config.hidden_size,
                create_embedding<Embedding>(&w_ctx_, config),
                create_final_norm<RMSNorm>(&w_ctx_, config),
                config.tie_word_embeddings ? nullptr : create_lm_head(&w_ctx_, config, false),
                create_layer);

            batch_input = config.sliding_window - 1;
            //w_ctx_.check_used_mem_size(true);
        }

        void load(ModelLoader &loader) override
        {
            loader.add_tensor_name_translations({
                {".sinks",                                          ".softmax_offset"},
                {".mlp.mlp1.gate.",                                 ".mlp.gate."},
                {".mlp.mlp1.experts.",                              ".mlp.experts."},
                {".mlp2.",                                          ".shared_expert."},
            });

            BaseModelForConditionalGeneration::load(loader);
        }

    public:
        const Config config;
    };

    REGISTER_MODEL_LOADER(FLINT, flint, 1);
}