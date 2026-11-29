#include "layers.h"
#include <algorithm>
#include <cmath>
#include <codecvt>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <locale>
#include <random>
#include <regex>
#include <string>
#include <functional>
#include "backend.h"

#include "ggml-cpu.h"

#undef MIN
#undef MAX

#define MIN(a, b) ((a) < (b) ? (a) : (b))
#define MAX(a, b) ((a) > (b) ? (a) : (b))

namespace chatllm
{

    float softplus(float input, float beta, float threshold)
    {
        if (input * beta > threshold) return input;
        return (1/beta) * logf(1 + expf(beta * input));
    }

#include "custom_ops.cpp"

    ggml::type ggml::type_of(const ggml::tensor *a)
    {
        return a->type;
    }

    ggml::type ggml::type_of(const ggml::tensor &a)
    {
        return a.type;
    }

    std::string ggml::type_to_str(type t)
    {
        auto traits = ggml_get_type_traits(t);
        return traits->type_name;
    }

    bool ggml::str_to_type(const std::string &str, type *t)
    {
        if (strcasecmp(str.c_str(), "q8") == 0)
        {
            *t = ggml::type::GGML_TYPE_Q8_0;
            return true;
        }

        for (int i = 0; i < GGML_TYPE_COUNT; ++i)
        {
            auto traits = ggml_get_type_traits((type)i);
            if (strcasecmp(str.c_str(), traits->type_name) == 0)
            {
                *t = (type)i;
                return true;
            }
        }
        return false;
    }

    int ggml::str_to_type(const std::string &str, int fallback)
    {
        ggml::type t = ggml::type::GGML_TYPE_F32;
        if (ggml::str_to_type(str, &t))
            return t;

        return fallback;
    }

    ggml::type ggml::type_fallback(ggml::type type, int64_t last_dim)
    {
        const auto block_size = ggml::block_size(type);
        if (block_size == 1)
            return type;

        if (((last_dim % block_size) == 0))
            return type;

        // try Q8_0
        if (((last_dim % ggml::block_size(ggml::type::GGML_TYPE_Q8_0)) == 0))
            return ggml::type::GGML_TYPE_Q8_0;

        return ggml::type::GGML_TYPE_F16;
    }

    int64_t ggml::block_size(const ggml::tensor *tensor)
    {
        return ggml::block_size(ggml::type_of(tensor));
    }

    int64_t ggml::block_size(ggml::type type)
    {
        return ggml_blck_size(type);
    }

    int64_t ggml::row_size(const ggml::tensor *tensor)
    {
        return ggml::row_size(ggml::type_of(tensor), ggml::get_dim(tensor, 0));
    }

    int64_t ggml::row_size(ggml::type type, int64_t ne0)
    {
        return ggml_row_size(type, ne0);
    }

    int64_t ggml::align_nelements(ggml::type type, int64_t ne0)
    {
        CHATLLM_CHECK(!is_quantized(type));
        return GGML_PAD(row_size(type, ne0),  GGML_MEM_ALIGN) / element_size(type);
    }

    bool ggml::is_quantized(const ggml::tensor *tensor)
    {
        return ggml::is_quantized(ggml::type_of(tensor));
    }

    bool ggml::is_quantized(type t)
    {
        return ggml_is_quantized(t);
    }

    bool ggml::is_view_op(ggml::tensor *a)
    {
        enum ggml_op op = a->op;
        return ggml_backend_is_view_op(op);
    }

    const char *ggml::op_name(ggml::tensor *a)
    {
        return ggml_op_name(a->op);
    }

    bool ggml::maybe_inplace_op(ggml::tensor *a)
    {
        return a->view_src != nullptr;
    }

    ggml::tensor *ggml::new_tensor_1d(ComputeContext *ctx, ggml::type type, int64_t ne0)
    {
        ggml::tensor *tensor = ggml_new_tensor_1d(ctx->get_ctx(), type, ne0);
        ctx->cb_new_tensor(tensor);
        return tensor;
    }

    ggml::tensor *ggml::new_tensor_2d(ComputeContext *ctx, ggml::type type, int64_t ne0, int64_t ne1)
    {
        ggml::tensor *tensor = ggml_new_tensor_2d(ctx->get_ctx(), type, ne0, ne1);
        ctx->cb_new_tensor(tensor);
        return tensor;
    }

    ggml::tensor *ggml::new_tensor_3d(ComputeContext *ctx, ggml::type type, int64_t ne0, int64_t ne1, int64_t ne2)
    {
        ggml::tensor *tensor = ggml_new_tensor_3d(ctx->get_ctx(), type, ne0, ne1, ne2);
        ctx->cb_new_tensor(tensor);
        return tensor;
    }

    ggml::tensor *ggml::new_tensor_4d(ComputeContext *ctx, ggml::type type, int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3)
    {
        ggml::tensor *tensor = ggml_new_tensor_4d(ctx->get_ctx(), type, ne0, ne1, ne2, ne3);
        ctx->cb_new_tensor(tensor);
        return tensor;
    }

    ggml::tensor *ggml::new_tensor_like(ComputeContext *ctx, ggml::tensor *a)
    {
        if (nullptr == a) return nullptr;
        return new_tensor_like(ctx, ggml::type_of(a), a);
    }

    ggml::tensor *ggml::new_tensor_like(ComputeContext *ctx, ggml::type type, ggml::tensor *a)
    {
        if (nullptr == a) return nullptr;
        return ggml::new_tensor_4d(ctx, type, ggml::get_dim(a, 0), ggml::get_dim(a, 1), ggml::get_dim(a, 2), ggml::get_dim(a, 3));
    }

    ggml::tensor *ggml::new_zeros(ComputeContext *ctx, ggml::type type, int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3)
    {
        // TODO: optimize (waiting for a proper operator)
        if (ctx->is_using_gpu())
        {
            ggml::tensor *r = ggml::new_tensor_4d(ctx, type, ne0, ne1, ne2, ne3);
                          r = ggml::scale_inplace(ctx, r, 0.0f);
            return r;
        }
        else
        {
            std::vector<ggml::tensor *> empty;
            return ggml::custom(ctx, ggml_custom_compute_forward_zeroes, 1, nullptr, empty, type, ne0, ne1, ne2, ne3);
        }
    }

    void ggml::set_input(ggml::tensor *a)
    {
        ggml_set_input(a);
    }

    void ggml::set_output(ggml::tensor *a)
    {
        ggml_set_output(a);
    }

    void ggml::set_name(ggml::tensor *tensor, const char *name)
    {
        ggml_set_name(tensor, name);
    }

    const char *ggml::get_name(tensor *tensor)
    {
        return ggml_get_name(tensor);
    }

    float ggml::at(ggml::tensor *a, int64_t i, int64_t j, int64_t k, int64_t l)
    {
        auto p = (char *)a->data + l*a->nb[3] + k*a->nb[2] + j*a->nb[1] + i*a->nb[0];
        switch (ggml::type_of(a))
        {
        case ggml::type::GGML_TYPE_F16:
            return ggml_fp16_to_fp32(*(ggml_fp16_t *)p);
        case ggml::type::GGML_TYPE_F32:
            return *(float *)p;
        default:
            CHATLLM_CHECK(false) << "unsupported type";
            return 0.0f;
        }
    }

    ggml::tensor *ggml::init_tensor(ggml::tensor  *tensor,
        ggml::type type,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3)
    {
        int64_t ne[4] = {ne0, ne1, ne2, ne3};
        return ggml::init_tensor(tensor, type, 4, ne);
    }

    ggml::tensor *ggml::init_tensor(ggml::tensor  *tensor, ggml::tensor *like)
    {
        int64_t ne[4] = {ggml::get_dim(like, 0), ggml::get_dim(like, 1), ggml::get_dim(like, 2), ggml::get_dim(like, 3)};
        return ggml::init_tensor(tensor, ggml::type_of(like), 4, ne);
    }

    ggml::tensor *ggml::init_tensor(ggml::tensor *tensor,
        ggml::type    type,
        int           n_dims,
        const int64_t * ne)
    {
        ggml::tensor *result = tensor;

        *result = ggml::tensor {
            /*.type         =*/ type,
            /*.buffer       =*/ NULL,
            /*.ne           =*/ { 1, 1, 1, 1 },
            /*.nb           =*/ { 0, 0, 0, 0 },
            /*.op           =*/ GGML_OP_NONE,
            /*.op_params    =*/ { 0 },
            /*.flags        =*/ 0,
            /*.src          =*/ { NULL },
            /*.view_src     =*/ NULL,
            /*.view_offs    =*/ 0,
            /*.data         =*/ NULL,
            /*.name         =*/ { 0 },
            /*.extra        =*/ NULL,
            /*.padding      =*/ { 0 },
        };

        for (int i = 0; i < n_dims; i++) {
            result->ne[i] = ne[i];
        }

        change_type(result, type);

        return result;
    }

    void ggml::change_type(ggml::tensor  *tensor, ggml::type type)
    {
        tensor->type = type;
        tensor->nb[0] = ggml_type_size(type);
        tensor->nb[1] = tensor->nb[0]*(tensor->ne[0]/ggml::block_size(type));
        for (int i = 2; i < GGML_MAX_DIMS; i++) {
            tensor->nb[i] = tensor->nb[i - 1] * tensor->ne[i - 1];
        }
    }

    size_t ggml::element_size(const ggml::tensor * tensor)
    {
        return element_size(type_of(tensor));
    }

    size_t ggml::element_size(ggml::type type)
    {
        return ggml_type_size(type);
    }

    size_t ggml::nbytes(const ggml::tensor * tensor)
    {
        return ggml_nbytes(tensor);
    }

    size_t ggml::tensor_overhead(void)
    {
        return ggml_tensor_overhead();
    }

    int ggml::n_dims(const ggml::tensor * tensor)
    {
        return ggml_n_dims(tensor);
    }

    int ggml::get_dim(const ggml::tensor * tensor, int dim)
    {
        return (int)tensor->ne[dim];
    }

    void ggml::set_dim(ggml::tensor * tensor, int dim, int64_t n)
    {
        tensor->ne[dim] = n;
    }

    int ggml::max_dims(void)
    {
        return GGML_MAX_DIMS;
    }

    void ggml::get_shape(const ggml::tensor * tensor, std::vector<int> &shape)
    {
        shape.resize(max_dims());
        for (int i = 0; i < max_dims(); i++)
            shape[i] = get_dim(tensor, i);
    }

    void ggml::get_shape(const ggml::tensor * tensor, std::vector<int64_t> &shape)
    {
        shape.resize(max_dims());
        for (int i = 0; i < max_dims(); i++)
            shape[i] = get_dim(tensor, i);
    }

    std::vector<int64_t> ggml::shape_of(const ggml::tensor * tensor)
    {
        std::vector<int64_t> r;
        get_shape(tensor, r);
        return r;
    }

    void ggml::from_float(ggml::type type, const float *src, void  *dst, int64_t ne0, int64_t n_rows)
    {
        if (ggml::type::GGML_TYPE_F32 == type)
        {
            memcpy(dst, src, ne0 * n_rows * sizeof(float));
            return;
        }
        auto f = ggml_get_type_traits(type)->from_float_ref;
        CHATLLM_CHECK(f) << "ggml::from_float: type not supported: " << type;

        auto s = ggml_row_size(type, ne0);
        utils::parallel_for(0, n_rows, [=](int64_t nth) {
            auto p = (              src) + nth * ne0;
            auto q = ((const char *)dst) + nth * s;
            f(p, (void *)q , ne0);
        });
    }

    void ggml::to_float  (ggml::type type, const void  *src, float *dst, const int64_t ne0, const int64_t n_rows)
    {
        auto f = ggml_get_type_traits(type)->to_float;
        auto s = ggml_row_size(type, ne0);
        utils::parallel_for(0, n_rows, [=](int64_t nth) {
            auto p = ((const char *)src) + nth * s;
            auto q = (              dst) + nth * ne0;
            f((const void *)p, q , ne0);
        });
    }

    uint16_t ggml::fp32_to_fp16(float value)
    {
        return ggml_fp32_to_fp16(value);
    }

    ggml::tensor * ggml::fill(ComputeContext *ctx, ggml::tensor *a, float value)
    {
        ggml::tensor *tensor = ggml_fill(ctx->get_ctx(), a, value);
        ctx->cb_op_tensor(tensor);
        return tensor;
    }

    ggml::tensor * ggml::eye(ComputeContext *ctx, int64_t ne0, ggml::type type)
    {
        ggml::tensor *tensor = ggml::new_tensor_1d(ctx, type, ne0);
        ggml::set_input(tensor);
        tensor = ggml_fill_inplace(ctx->get_ctx(), tensor, 1.0f);
        tensor = ggml_diag(ctx->get_ctx(), tensor);
        return tensor;
    }

    ggml::tensor *ggml::inplace_act(ComputeContext *ctx, ActFunc act, ggml::tensor *input)
    {
        ggml::tensor *tensor = nullptr;
        switch (act)
        {
        case ActFunc::GELU:
            tensor = ggml_gelu_inplace(ctx->get_ctx(), input);
            ctx->cb_op_tensor(tensor);
            break;
        case ActFunc::GELU_QUICK:
            tensor = ggml_gelu_quick_inplace(ctx->get_ctx(), input);
            ctx->cb_op_tensor(tensor);
            break;
        case ActFunc::SILU:
            tensor = ggml_silu_inplace(ctx->get_ctx(), input);
            ctx->cb_op_tensor(tensor);
            break;
        case ActFunc::Tanh:
            tensor = ggml_tanh_inplace(ctx->get_ctx(), input);
            ctx->cb_op_tensor(tensor);
            break;
        case ActFunc::RELU:
            tensor = ggml_relu_inplace(ctx->get_ctx(), input);
            ctx->cb_op_tensor(tensor);
            break;
        case ActFunc::RELU2:
            tensor = ggml_relu_inplace(ctx->get_ctx(), input);
            ctx->cb_op_tensor(tensor);
            tensor = ggml_sqr_inplace(ctx->get_ctx(), tensor);
            ctx->cb_op_tensor(tensor);
            break;
        case ActFunc::SIGMOID:
            tensor = ggml_sigmoid_inplace(ctx->get_ctx(), input);
            ctx->cb_op_tensor(tensor);
            break;
        default:
            CHATLLM_CHECK(false) << "not implemented act function: " << act;
            return NULL;
        }
        return tensor;
    }

    ggml::tensor *ggml::act(ComputeContext *ctx, ActFunc act, ggml::tensor *input)
    {
        ggml::tensor *tensor = nullptr;
        switch (act)
        {
        case ActFunc::GELU:
            tensor = ggml_gelu(ctx->get_ctx(), input);
            ctx->cb_op_tensor(tensor);
            break;
        case ActFunc::GELU_QUICK:
            tensor = ggml_gelu_quick(ctx->get_ctx(), input);
            ctx->cb_op_tensor(tensor);
            break;
        case ActFunc::SILU:
            tensor = ggml_silu(ctx->get_ctx(), input);
            ctx->cb_op_tensor(tensor);
            break;
        case ActFunc::Tanh:
            tensor = ggml_tanh(ctx->get_ctx(), input);
            ctx->cb_op_tensor(tensor);
            break;
        case ActFunc::RELU:
            tensor = ggml_relu(ctx->get_ctx(), input);
            ctx->cb_op_tensor(tensor);
            break;
        case ActFunc::RELU2:
            tensor = ggml_relu(ctx->get_ctx(), input);
            ctx->cb_op_tensor(tensor);
            tensor = ggml_sqr(ctx->get_ctx(), tensor);
            ctx->cb_op_tensor(tensor);
            break;
        case ActFunc::SWISH:
            tensor = ggml_swiglu(ctx->get_ctx(), input);
            ctx->cb_op_tensor(tensor);
            tensor = ggml_mul(ctx->get_ctx(), tensor, input);
            ctx->cb_op_tensor(tensor);
            break;
        case ActFunc::SIGMOID:
            tensor = ggml_sigmoid(ctx->get_ctx(), input);
            ctx->cb_op_tensor(tensor);
            break;
        case ActFunc::SWIGLU:
            tensor = ggml_swiglu(ctx->get_ctx(), input);
            ctx->cb_op_tensor(tensor);
            break;
        default:
            CHATLLM_CHECK(false) << "not implemented act function: " << act;
            return NULL;
        }
        return tensor;
    }

    ggml::tensor *ggml::scale(ComputeContext *ctx, ggml::tensor *a, float s)
    {
        ggml::tensor *tensor = ggml_scale(ctx->get_ctx(), a, s);
        ctx->cb_op_tensor(tensor);
        return tensor;
    }

    ggml::tensor *ggml::scale_inplace(ComputeContext *ctx, ggml::tensor *a, float  s)
    {
        ggml::tensor *tensor = ggml_scale_inplace(ctx->get_ctx(), a, s);
        ctx->cb_op_tensor(tensor);
        return tensor;
    }

    ggml::tensor *ggml::scale(ComputeContext *ctx, ggml::tensor *a, float  s, float b)
    {
        ggml::tensor *tensor = ggml_scale_bias(ctx->get_ctx(), a, s, b);
        ctx->cb_op_tensor(tensor);
        return tensor;
    }

    ggml::tensor *ggml::abs(ComputeContext *ctx, ggml::tensor *a)
    {
        ggml::tensor *tensor = ggml_abs(ctx->get_ctx(), a);
        ctx->cb_op_tensor(tensor);
        return tensor;
    }

    ggml::tensor *ggml::neg(ComputeContext *ctx, ggml::tensor *a)
    {
        ggml::tensor *tensor = ggml_neg(ctx->get_ctx(), a);
        ctx->cb_op_tensor(tensor);
        return tensor;
    }

    ggml::tensor *ggml::sign(ComputeContext *ctx, ggml::tensor *a)
    {
        ggml::tensor *tensor = ggml_sgn(ctx->get_ctx(), a);
        ctx->cb_op_tensor(tensor);
        return tensor;
    }

    ggml::tensor *ggml::step(ComputeContext *ctx, ggml::tensor *a)
    {
        ggml::tensor *tensor = ggml_step(ctx->get_ctx(), a);
        ctx->cb_op_tensor(tensor);
        return tensor;
    }

    ggml::tensor *ggml::exp(ComputeContext *ctx, ggml::tensor *a)
    {
        ggml::tensor *tensor = ggml_exp(ctx->get_ctx(), a);
        ctx->cb_op_tensor(tensor);
        return tensor;
    }

    ggml::tensor *ggml::clamp(ComputeContext *ctx, ggml::tensor *a, float min, float max)
    {
        if (!ggml::is_contiguous(a))
        {
            a = ggml::cont(ctx, a);
        }
        ggml::tensor *tensor = ggml_clamp(ctx->get_ctx(), a, min, max);
        ctx->cb_op_tensor(tensor);
        return tensor;
    }

    ggml::tensor *ggml::avg_pool_2d(ComputeContext *ctx, ggml::tensor *a, int kernel_size, int stride, float padding)
    {
        ggml::tensor *tensor = ggml::avg_pool_2d(ctx, a, kernel_size, kernel_size, stride, stride, padding, padding);
        return tensor;
    }

    ggml::tensor *ggml::avg_pool_2d(ComputeContext *ctx, ggml::tensor *a,
            int                   k0,
            int                   k1,
            int                   s0,
            int                   s1,
            float                 p0,
            float                 p1)
    {
        if (!ggml::is_contiguous(a))
            a = ggml::cont(ctx, a);
        ggml::tensor *tensor = ggml_pool_2d(ctx->get_ctx(), a, GGML_OP_POOL_AVG, k0, k1, s0, s1, p0, p1);
        ctx->cb_op_tensor(tensor);
        return tensor;
    }

    ggml::tensor *ggml::avg_pool_1d(ComputeContext *ctx, ggml::tensor *a, int kernel_size, int stride, int padding)
    {
        if (!ggml::is_contiguous(a))
            a = ggml::cont(ctx, a);
        ggml::tensor *tensor = ggml_pool_1d(ctx->get_ctx(), a, GGML_OP_POOL_AVG, kernel_size, stride, padding);
        ctx->cb_op_tensor(tensor);
        return tensor;
    }

    ggml::tensor *ggml::get_rows(ComputeContext *ctx, ggml::tensor  * a, ggml::tensor  * b)
    {
        ggml::tensor *tensor = ggml_get_rows(ctx->get_ctx(), a, b);
        ctx->cb_op_tensor(tensor);
        return tensor;
    }

    ggml::tensor *ggml::set_rows(ComputeContext *ctx, ggml::tensor *a, ggml::tensor *indices, ggml::tensor *source)
    {
        // CAUTION: result is a view of source
        build_forward_expand(ctx, a);
        ggml::tensor *tensor = ggml_set_rows(ctx->get_ctx(), a, source, indices);
        ctx->cb_op_tensor(tensor);
        return tensor;
    }

    ggml::tensor *ggml::mul_mat(ComputeContext *ctx, ggml::tensor  * a, ggml::tensor  * b)
    {
        ggml::tensor *tensor = ggml_mul_mat(ctx->get_ctx(), a, b);
        ctx->cb_op_tensor(tensor);
        return tensor;
    }

    ggml::tensor *ggml::mul_mat_id(ComputeContext *ctx, ggml::tensor *as, ggml::tensor *b, ggml::tensor  *ids)
    {
        ggml::tensor *tensor = ggml_mul_mat_id(ctx->get_ctx(), as, b, ids);
        ctx->cb_op_tensor(tensor);
        return tensor;
    }

    ggml::tensor *ggml::add_id(ComputeContext *ctx, ggml::tensor *as, ggml::tensor *b, ggml::tensor  *ids)
    {
        ggml::tensor *tensor = ggml_add_id(ctx->get_ctx(), as, b, ids);
        ctx->cb_op_tensor(tensor);
        return tensor;
    }

    ggml::tensor *ggml::add_inplace(ComputeContext *ctx, ggml::tensor * a, ggml::tensor * b)
    {
        ggml::tensor *tensor = ggml_add_inplace(ctx->get_ctx(), a, b);
        ctx->cb_op_tensor(tensor);
        return tensor;
    }

    ggml::tensor *ggml::sub_inplace(ComputeContext *ctx, ggml::tensor * a, ggml::tensor * b)
    {
        ggml::tensor *tensor = ggml_sub_inplace(ctx->get_ctx(), a, b);
        ctx->cb_op_tensor(tensor);
        return tensor;
    }

    ggml::tensor *ggml::view_1d(ComputeContext *ctx, ggml::tensor  *a, int64_t ne0, size_t offset)
    {
        ggml::tensor *tensor = ggml_view_1d(ctx->get_ctx(), a, ne0, offset);
        ctx->cb_op_tensor(tensor);
        return tensor;
    }

    ggml::tensor *ggml::view_2d(ComputeContext *ctx, ggml::tensor  *a, int64_t ne0, int64_t ne1, size_t nb1, size_t offset)
    {
        ggml::tensor *tensor = ggml_view_2d(ctx->get_ctx(), a, ne0, ne1, nb1, offset);
        ctx->cb_op_tensor(tensor);
        return tensor;
    }

    ggml::tensor *ggml::view_3d(ComputeContext *ctx, ggml::tensor  *a, int64_t ne0, int64_t ne1, int64_t ne2, size_t nb1, size_t nb2, size_t offset)
    {
        ggml::tensor *tensor = ggml_view_3d(ctx->get_ctx(), a, ne0, ne1, ne2, nb1, nb2, offset);
        ctx->cb_op_tensor(tensor);
        return tensor;
    }

    ggml::tensor *ggml::view_4d(ComputeContext *ctx, ggml::tensor  *a, int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3, size_t nb1, size_t nb2, size_t nb3, size_t offset)
    {
        ggml::tensor *tensor = ggml_view_4d(ctx->get_ctx(), a, ne0, ne1, ne2, ne3, nb1, nb2, nb3, offset);
        ctx->cb_op_tensor(tensor);
        return tensor;
    }

    ggml::tensor *ggml::reshape_1d(ComputeContext *ctx, ggml::tensor *a, int64_t ne0)
    {
        if (!ggml::is_contiguous(a))
            a = ggml::cont(ctx, a);
        ggml::tensor *tensor = ggml_reshape_1d(ctx->get_ctx(), a, ne0);
        ctx->cb_op_tensor(tensor);
        return tensor;
    }

    ggml::tensor *ggml::reshape_2d(ComputeContext *ctx, ggml::tensor *a, int64_t ne0, int64_t ne1)
    {
        if (!ggml::is_contiguous(a))
            a = ggml::cont(ctx, a);
        ggml::tensor *tensor = ggml_reshape_2d(ctx->get_ctx(), a, ne0, ne1);
        ctx->cb_op_tensor(tensor);
        return tensor;
    }

    ggml::tensor *ggml::reshape_3d(ComputeContext *ctx, ggml::tensor *a, int64_t ne0, int64_t ne1, int64_t ne2)
    {
        if (!ggml::is_contiguous(a))
            a = ggml::cont(ctx, a);
        ggml::tensor *tensor = ggml_reshape_3d(ctx->get_ctx(), a, ne0, ne1, ne2);
        ctx->cb_op_tensor(tensor);
        return tensor;
    }

    ggml::tensor *ggml::reshape_4d(ComputeContext *ctx, ggml::tensor *a, int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3)
    {
        if (!ggml::is_contiguous(a))
            a = ggml::cont(ctx, a);
        ggml::tensor *tensor = ggml_reshape_4d(ctx->get_ctx(), a, ne0, ne1, ne2, ne3);
        ctx->cb_op_tensor(tensor);
        return tensor;
    }

    ggml::tensor *ggml::reshape(ComputeContext *ctx, ggml::tensor *a, int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3)
    {
        int64_t ne[GGML_MAX_DIMS] = { ne0, ne1, ne2, ne3 };
        CHATLLM_CHECK(GGML_MAX_DIMS == 4);

        int neg_item = -1;
        int64_t n = 1;
        for (int i = 0; i < GGML_MAX_DIMS; i++)
        {
            if (ne[i] >= 1)
                n *= ne[i];
            else
            {
                CHATLLM_CHECK(neg_item < 0);
                neg_item = i;
            }
        }

        if (neg_item >= 0)
        {
            ne[neg_item] = ggml::nelements(a) / n;
        }
        return ggml::reshape_4d(ctx, a, ne[0], ne[1], ne[2], ne[3]);
    }

    ggml::tensor *ggml::flatten(ComputeContext *ctx, ggml::tensor *a)
    {
        CHATLLM_CHECK(ggml::is_contiguous(a));
        ggml::tensor *r = ggml::reshape(ctx, a, ggml::nelements(a));
        return r;
    }

    ggml::tensor *ggml::unsqueeze(ComputeContext *ctx, ggml::tensor *a, int dim)
    {
        CHATLLM_CHECK((0 <= dim) & (dim < GGML_MAX_DIMS - 1));
        CHATLLM_CHECK(ggml::n_dims(a) < GGML_MAX_DIMS);
        int64_t dims[GGML_MAX_DIMS];
        for (int i = 0; i < GGML_MAX_DIMS; i++) dims[i] = ggml::get_dim(a, i);
        for (int i = GGML_MAX_DIMS - 1; i > dim; i--) dims[i] = dims[i - 1];
        dims[dim] = 1;
        auto r = ggml::reshape(ctx, a, dims[0], dims[1], dims[2], dims[3]);
        return r;
    }

    ggml::tensor *ggml::trig(ComputeContext *ctx, ggml::tensor *a, tri_type type)
    {
        ggml::tensor *tensor = ggml_tri(ctx->get_ctx(), a, (ggml_tri_type)type);
        ctx->cb_op_tensor(tensor);
        return tensor;
    }

    ggml::tensor *ggml::repeat(ComputeContext *ctx, ggml::tensor *a, ggml::tensor *b)
    {
        ggml::tensor *tensor = ggml_repeat(ctx->get_ctx(), a, b);
        ctx->cb_op_tensor(tensor);
        return tensor;
    }

    ggml::tensor *ggml::repeat(ComputeContext *ctx, ggml::tensor *a, int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3)
    {
        ggml::tensor *tensor = ggml_repeat_4d(ctx->get_ctx(), a,
            ne0 > 0 ? ne0 : ggml::get_dim(a, 0),
            ne1 > 0 ? ne1 : ggml::get_dim(a, 1),
            ne2 > 0 ? ne2 : ggml::get_dim(a, 2),
            ne3 > 0 ? ne3 : ggml::get_dim(a, 3));
        ctx->cb_op_tensor(tensor);
        return tensor;
    }

    ggml::tensor *ggml::repeat_interleave(ComputeContext *ctx, ggml::tensor *a, int repeat, int dim)
    {
        CHATLLM_CHECK(a->ne[3] == 1) << "too many dimensions";

        if (repeat <= 1) return a;

        if (0 == dim)
        {
            ggml::tensor *r = ggml::repeat(ctx, a, repeat * a->ne[0], a->ne[1], a->ne[2]);
            r = reshape_4d(ctx, r, a->ne[0], repeat, a->ne[1], a->ne[2]);
            r = permute(ctx, r, 1, 0, 2, 3);
            r = cont(ctx, r);
            r = reshape_3d(ctx, r, a->ne[0] * repeat, a->ne[1], a->ne[2]);

            return r;
        }
        else if (1 == dim)
        {
            ggml::tensor *r = ggml::repeat(ctx, a, a->ne[0], repeat * a->ne[1], a->ne[2]);
            r = reshape_4d(ctx, r, a->ne[0], a->ne[1], repeat, a->ne[2]);
            r = permute(ctx, r, 0, 2, 1, 3);
            r = cont(ctx, r);
            r = reshape_3d(ctx, r, a->ne[0], repeat * a->ne[1], a->ne[2]);

            return r;
        }
        else if (2 == dim)
        {
            ggml::tensor *r = ggml::repeat(ctx, a, a->ne[0], a->ne[1], repeat * a->ne[2]);
            r = reshape_4d(ctx, r, a->ne[0], a->ne[1], a->ne[2], repeat);
            r = permute(ctx, r, 0, 1, 3, 2);
            r = cont(ctx, r);
            r = reshape_3d(ctx, r, a->ne[0], a->ne[1], repeat * a->ne[2]);

            return r;
        }
        else
        {
            CHATLLM_CHECK(false) << "unsupported dim = " << dim;
            return nullptr;
        }
    }

    ggml::tensor *ggml::permute(ComputeContext *ctx, ggml::tensor *a, int axis0, int axis1, int axis2, int axis3)
    {
        ggml::tensor *tensor = ggml_permute(ctx->get_ctx(), a, axis0, axis1, axis2, axis3);
        ctx->cb_op_tensor(tensor);
        return tensor;
    }

    ggml::tensor *ggml::flip(ComputeContext *ctx, ggml::tensor *a, int dim)
    {
        ggml::tensor *tensor = ggml::map_custom1(ctx, a, ggml_compute_forward_flip, GGML_N_TASKS_MAX, (void *)(intptr_t)dim);
        ctx->cb_op_tensor(tensor);
        return tensor;
    }

    ggml::tensor *ggml::interpolate(ComputeContext *ctx, ggml::tensor *a, InterpolateMode mode, float scale_factor)
    {
        return interpolate(ctx, a, mode,
            int64_t(a->ne[0] * scale_factor), int64_t(a->ne[1] * scale_factor),
            a->ne[2], a->ne[3]);
    }

    ggml::tensor *ggml::interpolate(ComputeContext *ctx, ggml::tensor *a, InterpolateMode mode, int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3)
    {
        switch (mode)
        {
        case InterpolateMode::Nearest:
            {
                ggml::tensor *tensor = ggml_interpolate(ctx->get_ctx(), a, (int)ne0, (int)ne1, (int)ne2, (int)ne3, GGML_SCALE_MODE_NEAREST);
                ctx->cb_op_tensor(tensor);
                return tensor;
            }
        case InterpolateMode::Bilinear:
            {
                ggml::tensor *tensor = ggml_interpolate(ctx->get_ctx(), a, (int)ne0, (int)ne1, (int)ne2, (int)ne3, GGML_SCALE_MODE_BILINEAR);
                ctx->cb_op_tensor(tensor);
                return tensor;
            }
        case InterpolateMode::Bicubic:
            {
                CHATLLM_CHECK(ggml::get_dim(a, 2) == ne2);
                CHATLLM_CHECK(ggml::get_dim(a, 3) == ne3);

                if ((ggml::get_dim(a, 0) == ne0) && (ggml::get_dim(a, 1) == ne1))
                    return a;

                std::vector<tensor *> tensors;
                tensors.push_back(a);

                ggml::tensor *tensor = custom(ctx, ggml_compute_forward_bicubic, GGML_N_TASKS_MAX, nullptr, tensors,
                        ggml::type_of(a), ne0, ne1, ne2, ne3);
                return tensor;
            }
        default:
            {
                CHATLLM_CHECK(false) << "not implemented interpolate mode: " << mode;
                return NULL;
            }
        }
    }

    ggml::tensor *ggml::norm(ComputeContext *ctx, ggml::tensor *a, float eps)
    {
        if (!ggml::is_contiguous(a))
            a = ggml::cont(ctx, a);
        ggml::tensor *tensor = ggml_norm(ctx->get_ctx(), a, eps);
        ctx->cb_op_tensor(tensor);
        return tensor;
    }

    ggml::tensor *ggml::norm_p2(ComputeContext *ctx, ggml::tensor *a, float eps)
    {
        if (!ggml::is_contiguous(a))
            a = ggml::cont(ctx, a);
        ggml::tensor *tensor = ggml_l2_norm(ctx->get_ctx(), a, eps);
        ctx->cb_op_tensor(tensor);
        return tensor;
    }

    ggml::tensor *ggml::norm_inplace(ComputeContext *ctx, ggml::tensor *a, float eps)
    {
        ggml::tensor *tensor = ggml_norm_inplace(ctx->get_ctx(), a, eps);
        ctx->cb_op_tensor(tensor);
        return tensor;
    }

    ggml::tensor *ggml::group_norm(ComputeContext *ctx, ggml::tensor *a, int n_groups, float eps)
    {
        ggml::tensor *tensor = ggml_group_norm(ctx->get_ctx(), a, n_groups, eps);
        ctx->cb_op_tensor(tensor);
        return tensor;
    }

    ggml::tensor *ggml::group_norm_inplace(ComputeContext *ctx, ggml::tensor *a, int n_groups, float eps)
    {
        ggml::tensor *tensor = ggml_group_norm_inplace(ctx->get_ctx(), a, n_groups, eps);
        ctx->cb_op_tensor(tensor);
        return tensor;
    }

    ggml::tensor *ggml::rms_norm_inplace(ComputeContext *ctx, ggml::tensor *a, float eps)
    {
        ggml::tensor *tensor = ggml_rms_norm_inplace(ctx->get_ctx(), a, eps);
        ctx->cb_op_tensor(tensor);
        return tensor;
    }

    ggml::tensor *ggml::rms_norm(ComputeContext *ctx, ggml::tensor *a, float eps)
    {
        ggml::tensor *tensor = ggml_rms_norm(ctx->get_ctx(), a, eps);
        ctx->cb_op_tensor(tensor);
        return tensor;
    }

    ggml::tensor *ggml::simple_norm(ComputeContext *ctx, ggml::tensor *a, float eps)
    {
        int hidden_size = (int)a->ne[0];
        float scale = 1.0f / sqrtf((float)hidden_size);
        ggml::tensor *tensor = ggml::rms_norm(ctx, a, eps);
        tensor = ggml::scale(ctx, tensor, scale);
        return tensor;
    }

    ggml::tensor *ggml::rope(ComputeContext *ctx, ggml::tensor *a, ggml::tensor *b, int n_dims, int mode)
    {
        ggml::tensor *tensor = ggml_rope(ctx->get_ctx(), a, b, n_dims, mode);
        ctx->cb_op_tensor(tensor);
        return tensor;
    }

    ggml::tensor *ggml::rope_ext(ComputeContext *ctx, ggml::tensor *a, ggml::tensor *pos, ggml::tensor *freq_factors,
                                            int   n_dims, int   mode, int   n_ctx_orig,
                                            float freq_base, float freq_scale, float ext_factor,
                                            float attn_factor, float beta_fast, float beta_slow,
                                            const int *sections)
    {
        ggml::tensor *tensor;
        if (sections)
        {
            CHATLLM_CHECK(mode & GGML_ROPE_TYPE_MROPE);
            tensor = ggml_rope_multi(ctx->get_ctx(), a, pos, freq_factors,
                                n_dims, (int *)sections, mode, n_ctx_orig,
                                freq_base, freq_scale, ext_factor,
                                attn_factor, beta_fast, beta_slow);
        }
        else
        {
            CHATLLM_CHECK(0 == (mode & GGML_ROPE_TYPE_MROPE));
            tensor = ggml_rope_ext(ctx->get_ctx(), a, pos, freq_factors,
                                n_dims, mode, n_ctx_orig,
                                freq_base, freq_scale, ext_factor,
                                attn_factor, beta_fast, beta_slow);
        }
        ctx->cb_op_tensor(tensor);
        return tensor;
    }

    ggml::tensor *ggml::rope_inplace(ComputeContext *ctx, ggml::tensor *a, ggml::tensor *b, int n_dims, int mode)
    {
        ggml::tensor *tensor = ggml_rope_inplace(ctx->get_ctx(), a, b, n_dims, mode);
        ctx->cb_op_tensor(tensor);
        return tensor;
    }

    ggml::tensor *ggml::rope_ext_inplace(ComputeContext *ctx, ggml::tensor *a, ggml::tensor *pos, ggml::tensor *freq_factors,
                                            int   n_dims, int   mode, int   n_ctx_orig,
                                            float freq_base, float freq_scale, float ext_factor,
                                            float attn_factor, float beta_fast, float beta_slow,
                                            const int *sections)
    {
        ggml::tensor *tensor;

        if (sections)
        {
            CHATLLM_CHECK(mode & GGML_ROPE_TYPE_MROPE);
            tensor = ggml_rope_multi_inplace(ctx->get_ctx(), a, pos, freq_factors,
                                n_dims, (int *)sections, mode, n_ctx_orig,
                                freq_base, freq_scale, ext_factor,
                                attn_factor, beta_fast, beta_slow);
        }
        else
        {
            CHATLLM_CHECK(0 == (mode & GGML_ROPE_TYPE_MROPE));
            tensor = ggml_rope_ext_inplace(ctx->get_ctx(), a, pos, freq_factors,
                                n_dims, mode, n_ctx_orig,
                                freq_base, freq_scale, ext_factor,
                                attn_factor, beta_fast, beta_slow);
        }
        ctx->cb_op_tensor(tensor);
        return tensor;
    }

    ggml::tensor *ggml::rope_2d_inplace(ComputeContext *ctx, ggml::tensor *hidden, ggml::tensor *pos, ggml::tensor *freq_factors,
                                            int   n_dims, int n_ctx_orig,
                                            float freq_base, float freq_scale, float ext_factor,
                                            float attn_factor, float beta_fast, float beta_slow)
    {
        const int head_size = (int)ggml::get_dim(hidden, 0);
        const int heads     = (int)ggml::get_dim(hidden, 1);
        const int qlen      = (int)ggml::get_dim(hidden, 2);
        const int b         = (int)ggml::get_dim(hidden, 3);

        CHATLLM_CHECK(n_dims == head_size) << "TODO";

        auto pos_w = ggml::view_1d(ctx, pos, qlen, 0);
        auto pos_h = ggml::view_1d(ctx, pos, qlen, qlen * ggml::element_size(pos));

        // for mis-aligned access
        pos_h = ggml::dup(ctx, pos_h);

        ggml::tensor *part = ggml::view_4d(ctx, hidden, head_size / 2, heads, qlen, b,
                            ggml::row_size(hidden),
                            ggml::row_size(hidden) * heads,
                            ggml::row_size(hidden) * heads * qlen, 0);
        auto r1 = ggml::rope_ext_inplace(ctx, part, pos_w, freq_factors, n_dims / 2, RoPEMode::Original, n_ctx_orig,
                        freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow);
        ggml::build_forward_expand(ctx, r1);

        part = ggml::view_4d(ctx, hidden, head_size / 2, heads, qlen, b,
                            ggml::row_size(hidden),
                            ggml::row_size(hidden) * heads,
                            ggml::row_size(hidden) * heads * qlen,
                            ggml::element_size(hidden) * (head_size / 2));
        auto r2 = ggml::rope_ext_inplace(ctx, part, pos_h, freq_factors, n_dims / 2, RoPEMode::Original, n_ctx_orig,
                        freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow);
        ggml::build_forward_expand(ctx, r2);

        return hidden;
    }

    ggml::tensor *ggml::rope_2d(ComputeContext *ctx, ggml::tensor *hidden, ggml::tensor *pos, ggml::tensor *freq_factors,
                                            int   n_dims, int n_ctx_orig,
                                            float freq_base, float freq_scale, float ext_factor,
                                            float attn_factor, float beta_fast, float beta_slow, bool mode_original)
    {
        const int head_size = (int)ggml::get_dim(hidden, 0);
        const int heads     = (int)ggml::get_dim(hidden, 1);
        const int qlen      = (int)ggml::get_dim(hidden, 2);
        const int b         = (int)ggml::get_dim(hidden, 3);
        const auto mode     = mode_original ? RoPEMode::Original : RoPEMode::Interleaved;

        CHATLLM_CHECK(n_dims == head_size) << "TODO";

        auto pos_w = ggml::view_1d(ctx, pos, qlen, 0);
        auto pos_h = ggml::view_1d(ctx, pos, qlen, qlen * ggml::element_size(pos));

        // for mis-aligned access
        pos_h = ggml::dup(ctx, pos_h);

        ggml::tensor *part = ggml::view_4d(ctx, hidden, head_size / 2, heads, qlen, b,
                            ggml::row_size(hidden),
                            ggml::row_size(hidden) * heads,
                            ggml::row_size(hidden) * heads * qlen, 0);
        auto r1 = ggml::rope_ext(ctx, part, pos_w, freq_factors, n_dims / 2, mode, n_ctx_orig,
                        freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow);

        part = ggml::view_4d(ctx, hidden, head_size / 2, heads, qlen, b,
                            ggml::row_size(hidden),
                            ggml::row_size(hidden) * heads,
                            ggml::row_size(hidden) * heads * qlen,
                            ggml::element_size(hidden) * (head_size / 2));
        auto r2 = ggml::rope_ext(ctx, part, pos_h, freq_factors, n_dims / 2, mode, n_ctx_orig,
                        freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow);

        hidden = ggml::concat(ctx, r1, r2, 0);

        return hidden;
    }

    ggml::tensor *ggml::soft_max(ComputeContext *ctx, ggml::tensor *a)
    {
        ggml::tensor *tensor = ggml_soft_max(ctx->get_ctx(), a);
        ctx->cb_op_tensor(tensor);
        return tensor;
    }

    ggml::tensor *ggml::soft_max_inplace(ComputeContext *ctx, ggml::tensor *a)
    {
        ggml::tensor *tensor = ggml_soft_max_inplace(ctx->get_ctx(), a);
        ctx->cb_op_tensor(tensor);
        return tensor;
    }

    ggml_tensor  *ggml::soft_max_ext(ComputeContext *ctx,  ggml::tensor *a,  ggml::tensor *mask, float scale, float max_bias)
    {
        ggml::tensor *tensor = ggml_soft_max_ext(ctx->get_ctx(), a, mask, scale, max_bias);
        ctx->cb_op_tensor(tensor);
        return tensor;
    }

    void ggml::soft_max_attach_sinks(ggml::tensor *soft_max_result, ggml::tensor *sinks)
    {
        if (sinks)
            ggml_soft_max_add_sinks(soft_max_result, sinks);
    }

    ggml::tensor *ggml::sigmoid(ComputeContext *ctx, ggml::tensor *a)
    {
        ggml::tensor *tensor = ggml_sigmoid(ctx->get_ctx(), a);
        ctx->cb_op_tensor(tensor);
        return tensor;
    }

    ggml::tensor *ggml::diag_mask_inf(ComputeContext *ctx, ggml::tensor *a, int n_past)
    {
        ggml::tensor *tensor = ggml_diag_mask_inf(ctx->get_ctx(), a, n_past);
        ctx->cb_op_tensor(tensor);
        return tensor;
    }

    ggml::tensor *ggml::diag_mask_inf_inplace(ComputeContext *ctx, ggml::tensor *a, int n_past)
    {
        ggml::tensor *tensor = ggml_diag_mask_inf_inplace(ctx->get_ctx(), a, n_past);
        ctx->cb_op_tensor(tensor);
        return tensor;
    }

    ggml::tensor *ggml::mul(ComputeContext *ctx, ggml::tensor *a, ggml::tensor *b)
    {
        ggml::tensor *tensor = ggml_mul(ctx->get_ctx(), a, b);
        ctx->cb_op_tensor(tensor);
        return tensor;
    }

    ggml::tensor *ggml::div(ComputeContext *ctx, ggml::tensor *a, ggml::tensor *b)
    {
        ggml::tensor *tensor = ggml_div(ctx->get_ctx(), a, b);
        ctx->cb_op_tensor(tensor);
        return tensor;
    }

    ggml::tensor *ggml::int_div(ComputeContext *ctx, ggml::tensor *a, int b)
    {
        int *p = (int *)ctx->alloc_temp_param(sizeof(int));
        *p = b;
        return ggml::map_custom1(ctx, a, ggml_custom_int_div, GGML_N_TASKS_MAX, p);
    }

    ggml::tensor *ggml::sin(ComputeContext *ctx, ggml::tensor *a)
    {
        ggml::tensor *tensor = ggml_sin(ctx->get_ctx(), a);
        ctx->cb_op_tensor(tensor);
        return tensor;
    }

    ggml::tensor *ggml::cos(ComputeContext *ctx, ggml::tensor *a)
    {
        ggml::tensor *tensor = ggml_cos(ctx->get_ctx(), a);
        ctx->cb_op_tensor(tensor);
        return tensor;
    }

    ggml::tensor *ggml::square(ComputeContext *ctx, ggml::tensor *a)
    {
        ggml::tensor *tensor = ggml_sqr(ctx->get_ctx(), a);
        ctx->cb_op_tensor(tensor);
        return tensor;
    }

    ggml::tensor *ggml::sqrt(ComputeContext *ctx, ggml::tensor *a)
    {
        ggml::tensor *tensor = ggml_sqrt(ctx->get_ctx(), a);
        ctx->cb_op_tensor(tensor);
        return tensor;
    }

    ggml::tensor *ggml::log(ComputeContext *ctx, ggml::tensor *a)
    {
        ggml::tensor *tensor = ggml_log(ctx->get_ctx(), a);
        ctx->cb_op_tensor(tensor);
        return tensor;
    }

    ggml::tensor *ggml::tanh(ComputeContext *ctx, ggml::tensor *a)
    {
        ggml::tensor *tensor = ggml_tanh(ctx->get_ctx(), a);
        ctx->cb_op_tensor(tensor);
        return tensor;
    }

    ggml::tensor *ggml::randn_inplace(ComputeContext *ctx, ggml::tensor *a)
    {
        ggml::tensor *tensor = ggml::map_custom1_inplace(ctx, a, ggml_compute_forward_randn, GGML_N_TASKS_MAX, NULL);
        return tensor;
    }

    ggml::tensor *ggml::randn(ComputeContext *ctx, ggml::type type, int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3)
    {
        std::vector<ggml::tensor *> empty;
        ggml::tensor *tensor = ggml::custom(ctx, ggml_custom_compute_forward_randn, GGML_N_TASKS_MAX, NULL, empty, type, ne0, ne1, ne2, ne3);
        return tensor;
    }

    ggml::tensor *ggml::sum_rows(ComputeContext *ctx, ggml::tensor *a)
    {
        ggml::tensor *tensor = ggml_sum_rows(ctx->get_ctx(), a);
        ctx->cb_op_tensor(tensor);
        return tensor;
    }

    ggml::tensor *ggml::sum(ComputeContext *ctx, ggml::tensor *a, int dim)
    {
        if (dim == 0) return sum_rows(ctx, a);
        int axis0 = 0;
        int axis1 = 1;
        int axis2 = 2;
        int axis3 = 3;
        int64_t ne0 = ggml::get_dim(a, 0);
        int64_t ne1 = ggml::get_dim(a, 1);
        int64_t ne2 = ggml::get_dim(a, 2);
        int64_t ne3 = ggml::get_dim(a, 3);
        switch (dim)
        {
        case 1:
            axis0 = 1;
            axis1 = 0;
            ne1 = ne2;
            ne2 = ne3;
            ne3 = 1;
            break;
        case 2:
            axis0 = 2;
            axis2 = 0;
            ne2 = ne3;
            ne3 = 1;
            break;
        default:
            axis0 = 3;
            axis3 = 0;
            ne3 = 1;
            break;
        }

        a = ggml::permute(ctx, a, axis0, axis1, axis2, axis3);
        // PERFORMANCE: make sum_rows happy.
        if (ggml::type_of(a) != ggml::type::GGML_TYPE_F32)
            a = ggml::cast(ctx, a, ggml::type::GGML_TYPE_F32);
        else
            a = ggml::cont(ctx, a);
        a = ggml::sum_rows(ctx, a);
        a = ggml::permute(ctx, a, axis0, axis1, axis2, axis3);
        a = ggml::reshape(ctx, a, ne0, ne1, ne2, ne3);
        return a;
    }

    ggml::tensor *ggml::mean(ComputeContext *ctx, ggml::tensor *a)
    {
        ggml::tensor *tensor = ggml_mean(ctx->get_ctx(), a);
        ctx->cb_op_tensor(tensor);
        return tensor;
    }

    ggml::tensor *ggml::top_k(ComputeContext *ctx, ggml::tensor *a, int k)
    {
        ggml::tensor *tensor = ggml_top_k(ctx->get_ctx(), a, k);
        ctx->cb_op_tensor(tensor);
        return tensor;
    }

    ggml::tensor *ggml::ordering(ComputeContext *ctx, ggml::tensor *a, bool descending)
    {
        ggml::tensor *tensor = ggml_argsort(ctx->get_ctx(), a, descending ? GGML_SORT_ORDER_DESC : GGML_SORT_ORDER_ASC);
        ctx->cb_op_tensor(tensor);
        return tensor;
    }

    ggml::tensor *ggml::mul_inplace(ComputeContext *ctx, ggml::tensor *a, ggml::tensor *b)
    {
        ggml::tensor *tensor = ggml_mul_inplace(ctx->get_ctx(), a, b);
        ctx->cb_op_tensor(tensor);
        return tensor;
    }

    ggml::tensor *ggml::cpy(ComputeContext *ctx, ggml::tensor *src, ggml::tensor *dst)
    {
        ggml::tensor *tensor = ggml_cpy(ctx->get_ctx(), src, dst);
        ctx->cb_op_tensor(tensor);
        return tensor;
    }

    ggml::tensor *ggml::dup(ComputeContext *ctx, ggml::tensor *a)
    {
        ggml::tensor *tensor = ggml_dup(ctx->get_ctx(), a);
        ctx->cb_op_tensor(tensor);
        return tensor;
    }

    ggml::tensor *ggml::cont(ComputeContext *ctx, ggml::tensor *a)
    {
        ggml::tensor *tensor = ggml_cont(ctx->get_ctx(), a);
        ctx->cb_op_tensor(tensor);
        return tensor;
    }

    ggml::tensor *ggml::cast(ComputeContext *ctx, ggml::tensor *a, ggml::type type)
    {
        if (ggml::type_of(a) == type) return a;

        ggml::tensor *tensor = ggml_cast(ctx->get_ctx(), a, type);
        ctx->cb_op_tensor(tensor);
        return tensor;
    }

    ggml::tensor *ggml::transpose(ComputeContext *ctx, ggml::tensor *a)
    {
        ggml::tensor *tensor = ggml_transpose(ctx->get_ctx(), a);
        ctx->cb_op_tensor(tensor);
        return tensor;
    }

    ggml::tensor *ggml::concat(ComputeContext *ctx, ggml::tensor *a, ggml::tensor *b, int dim)
    {
        ggml::tensor *tensor = ggml_concat(ctx->get_ctx(), a, b, dim);
        ctx->cb_op_tensor(tensor);
        return tensor;
    }

    ggml::tensor *ggml::concat(ComputeContext *ctx, std::vector<ggml::tensor *> tensors, int dim)
    {
        // TODO: waiting for ggml new OP
        auto r = tensors[0];
        for (int i = 1; i < (int)tensors.size(); i++)
        {
            r = ggml::concat(ctx, r, tensors[i], dim);
        }
        return r;
    }

    ggml::tensor *ggml::pad(ComputeContext *ctx, ggml::tensor *a,
            int l0, int r0, int l1, int r1, int l2, int r2, int l3, int r3)
    {
        ggml::tensor *tensor = ggml_pad_ext(ctx->get_ctx(), a, l0, r0, l1, r1, l2, r2, l3, r3);
        ctx->cb_op_tensor(tensor);
        return tensor;
    }

    ggml::tensor *ggml::pad_reflect(ComputeContext *ctx, ggml::tensor *a,
            int l0, int r0, int l1, int r1, int l2, int r2, int l3, int r3)
    {
        CHATLLM_CHECK((l1 == 0) && (r1 == 0));
        CHATLLM_CHECK((l2 == 0) && (r2 == 0));
        CHATLLM_CHECK((l3 == 0) && (r3 == 0));
        ggml::tensor *tensor = ggml_pad_reflect_1d(ctx->get_ctx(), a, l0, r0);
        ctx->cb_op_tensor(tensor);
        return tensor;
    }

    ggml::tensor *ggml::add(ComputeContext *ctx, ggml::tensor * a, ggml::tensor * b)
    {
        //OPTIMIZE: some backends requires input to be continuous
        a = ggml::is_contiguous(a) ? a : ggml::cont(ctx, a);
        b = ggml::is_contiguous(b) ? b : ggml::cont(ctx, b);
        ggml::tensor *tensor = ggml_add(ctx->get_ctx(), a, b);
        ctx->cb_op_tensor(tensor);
        return tensor;
    }

    ggml::tensor *ggml::sub(ComputeContext *ctx, ggml::tensor * a, ggml::tensor * b)
    {
        ggml::tensor *tensor = ggml_sub(ctx->get_ctx(), a, b);
        ctx->cb_op_tensor(tensor);
        return tensor;
    }

    ggml::tensor *ggml::conv_2d(ComputeContext *ctx, ggml::tensor *kernel, ggml::tensor *data, int stride, int padding, int dilation)
    {
        return ggml::conv_2d(ctx, kernel, data, stride, stride, padding, padding, dilation, dilation);
    }

    ggml::tensor *ggml::conv_2d(ComputeContext *ctx, ggml::tensor *kernel, ggml::tensor *data,
        int stride0, int stride1, int padding0, int padding1, int dilation0, int dilation1)
    {
        ggml::tensor *tensor = ggml_conv_2d(ctx->get_ctx(), kernel, data, stride0, stride1, padding0, padding1, dilation0, dilation1);
        ctx->cb_op_tensor(tensor);
        return tensor;
    }

    ggml::tensor *ggml::conv_2d_depthwise(ComputeContext *ctx, ggml::tensor *kernel, ggml::tensor *data,
        int stride0, int stride1, int padding0, int padding1, int dilation0, int dilation1)
    {
        ggml::tensor *tensor = ggml_conv_2d_dw(ctx->get_ctx(), kernel, data, stride0, stride1, padding0, padding1, dilation0, dilation1);
        ctx->cb_op_tensor(tensor);
        return tensor;
    }

    ggml::tensor *ggml::conv_1d(ComputeContext *ctx, ggml::tensor *kernel, ggml::tensor *data, int stride, int padding, int dilation)
    {
        ggml::tensor *tensor = ggml_conv_1d(ctx->get_ctx(), kernel, data, stride, padding, dilation);
        ctx->cb_op_tensor(tensor);
        return tensor;
    }

    ggml::tensor *ggml::conv_1d_depthwise(ComputeContext *ctx, ggml::tensor *kernel, ggml::tensor *data, int stride, int padding, int dilation)
    {
        ggml::tensor *tensor = ggml_conv_1d_dw(ctx->get_ctx(), kernel, data, stride, padding, dilation);
        ctx->cb_op_tensor(tensor);
        return tensor;
    }

    ggml::tensor *ggml::conv_transposed_1d( ComputeContext *ctx, ggml::tensor *kernel, ggml::tensor *data, int stride, int padding, int dilation)
    {
        ggml::tensor *tensor = ggml_conv_transpose_1d(ctx->get_ctx(), kernel, data, stride, padding, dilation);
        ctx->cb_op_tensor(tensor);
        return tensor;
    }

    ggml::tensor *ggml::swiglu_oai(ComputeContext *ctx, ggml::tensor *gate, ggml::tensor *up, float alpha, float limit)
    {
        ggml::tensor *tensor = ggml_swiglu_oai(ctx->get_ctx(), gate, up, alpha, limit);
        ctx->cb_op_tensor(tensor);
        return tensor;
    }

    ggml::tensor *ggml::xielu(ComputeContext *ctx, ggml::tensor *input, float alpha_n, float alpha_p, float beta, float eps)
    {
        xielu_param *p = (xielu_param *)ctx->alloc_temp_param(sizeof(xielu_param));
        p->alpha_n = alpha_n;
        p->alpha_p = alpha_p;
        p->beta    = beta;
        p->eps     = eps;
        return ggml::map_custom1(ctx, input, ggml_custom_xielu, GGML_N_TASKS_MAX, p);
    }

    ggml::tensor *ggml::glu(ComputeContext *ctx, ggml::tensor *input, ActFunc act,
                bool swapped)
    {
        ggml_glu_op op = ggml_glu_op::GGML_GLU_OP_REGLU;
        switch (act)
        {
        case GELU:
            op = ggml_glu_op::GGML_GLU_OP_GEGLU;
            break;
        case GELU_QUICK:
            op = ggml_glu_op::GGML_GLU_OP_GEGLU_QUICK;
            break;
        case RELU:
        case RELU2:
            op = ggml_glu_op::GGML_GLU_OP_REGLU;
            break;
        case SWISH:
            op = ggml_glu_op::GGML_GLU_OP_SWIGLU;
            break;
        case SIGMOID:
            {
                if (!ggml::is_contiguous(input))
                    input = ggml::cont(ctx, input);
                auto x = ggml::view_4d(ctx, input, ggml::get_dim(input, 0) / 2, ggml::get_dim(input, 1), ggml::get_dim(input, 2), ggml::get_dim(input, 3),
                    ggml::row_size(input),
                    ggml::row_size(input) * ggml::get_dim(input, 1),
                    ggml::row_size(input) * ggml::get_dim(input, 1) * ggml::get_dim(input, 2),
                    0);
                auto g = ggml::view_4d(ctx, input, ggml::get_dim(input, 0) / 2, ggml::get_dim(input, 1), ggml::get_dim(input, 2), ggml::get_dim(input, 3),
                    ggml::row_size(input),
                    ggml::row_size(input) * ggml::get_dim(input, 1),
                    ggml::row_size(input) * ggml::get_dim(input, 1) * ggml::get_dim(input, 2),
                    ggml::row_size(input) / 2);
                if (swapped)
                {
                    auto t = g;
                    g = x;
                    x = t;
                }
                g = ggml::sigmoid(ctx, g);
                x = ggml::mul(ctx, x, g);
                return x;
            }
        default:
            CHATLLM_CHECK(false) << "unsupported op";
            return nullptr;
        }
        ggml::tensor *tensor = ggml_glu(ctx->get_ctx(), input, op, swapped);
        ctx->cb_op_tensor(tensor);
        return tensor;
    }

    ggml::tensor *ggml::logsumexp(ComputeContext *ctx, ggml::tensor *a)
    {
        std::vector<ggml::tensor *> inputs;
        inputs.push_back(a);

        return custom(ctx, ggml_custom_logsumexp, GGML_MAX_N_THREADS, nullptr, inputs, ggml::type::GGML_TYPE_F32,
            1, ggml::get_dim(a, 1), ggml::get_dim(a, 2), ggml::get_dim(a, 3));
    }

    ggml::tensor *ggml::softplus(ComputeContext *ctx, ggml::tensor *a)
    {
        ggml::tensor *tensor = ggml_softplus(ctx->get_ctx(), a);
        ctx->cb_op_tensor(tensor);
        return tensor;
    }

    ggml::tensor *ggml::cumsum(ComputeContext *ctx, ggml::tensor *a)
    {
        ggml::tensor *tensor = ggml_cumsum(ctx->get_ctx(), a);
        ctx->cb_op_tensor(tensor);
        return tensor;
    }

    ggml::tensor *ggml::categorical_entropy(ComputeContext *ctx, ggml::tensor *probs, ggml::tensor *logits)
    {
        CHATLLM_CHECK((probs != nullptr) ^ (logits != nullptr));
        if (logits)
        {
            auto lsp    = ggml::logsumexp(ctx, logits);
            logits      = ggml::sub(ctx, logits, lsp);
            probs       = ggml::soft_max(ctx, logits);
        }

        // else

        {
            logits = ggml::log(ctx, probs);
        }

        auto p_log_p = ggml::mul(ctx, logits, probs);
        auto r       = ggml::sum_rows(ctx, p_log_p);
        r            = ggml::scale(ctx, r, -1.0f);
        return r;
    }

    ggml::tensor *ggml::flash_attention(ComputeContext *ctx,
            ggml::tensor  * q,
            ggml::tensor  * k,
            ggml::tensor  * v,
            ggml::tensor  * mask,
            float           scale,
            float           max_bias,
            float           logit_softcap)
    {
        ggml::tensor *tensor = ggml_flash_attn_ext(ctx->get_ctx(), q, k, v, mask, scale, max_bias, logit_softcap);
        ctx->cb_op_tensor(tensor);
        return tensor;
    }

    ggml::tensor *ggml::gated_linear_attn(ComputeContext *ctx,
            struct ggml_tensor  * k,
            struct ggml_tensor  * v,
            struct ggml_tensor  * q,
            struct ggml_tensor  * g,
            struct ggml_tensor  * state,
            float scale)
    {
        ggml::tensor *tensor = ggml_gated_linear_attn(ctx->get_ctx(), q, k, v, g, state, scale);
        ctx->cb_op_tensor(tensor);
        return tensor;
    }

    ggml::tensor *ggml::map_custom1(ComputeContext *ctx, ggml::tensor *a, const ggml_custom1_op_t fun, int n_tasks, void *userdata)
    {
        ggml::tensor *tensor = ggml_map_custom1(ctx->get_ctx(), a, fun, n_tasks, userdata);
        ctx->cb_op_tensor(tensor);
        return tensor;
    }

    ggml::tensor *ggml::map_custom1_inplace(ComputeContext *ctx, ggml::tensor *a, const ggml_custom1_op_t fun, int n_tasks, void *userdata)
    {
        ggml::tensor *tensor = ggml_map_custom1_inplace(ctx->get_ctx(), a, fun, n_tasks, userdata);
        ctx->cb_op_tensor(tensor);
        return tensor;
    }

    ggml::tensor *ggml::map_custom2(ComputeContext *ctx, ggml::tensor *a, ggml::tensor *b, const ggml_custom2_op_t fun, int n_tasks, void *userdata)
    {
        ggml::tensor *tensor = ggml_map_custom2(ctx->get_ctx(), a, b, fun, n_tasks, userdata);
        ctx->cb_op_tensor(tensor);
        return tensor;
    }

    ggml::tensor *ggml::map_custom2_inplace(ComputeContext *ctx, ggml::tensor *a, ggml::tensor *b, const ggml_custom2_op_t fun, int n_tasks, void *userdata)
    {
        ggml::tensor *tensor = ggml_map_custom2_inplace(ctx->get_ctx(), a, b, fun, n_tasks, userdata);
        ctx->cb_op_tensor(tensor);
        return tensor;
    }

    ggml::tensor *ggml::map_custom3(ComputeContext *ctx, ggml::tensor *a, ggml::tensor *b, ggml::tensor *c, const ggml_custom3_op_t fun, int n_tasks, void *userdata)
    {
        ggml::tensor *tensor = ggml_map_custom3(ctx->get_ctx(), a, b, c, fun, n_tasks, userdata);
        ctx->cb_op_tensor(tensor);
        return tensor;
    }

    ggml::tensor *ggml::map_custom3_inplace(ComputeContext *ctx, ggml::tensor *a, ggml::tensor *b, ggml::tensor *c, const ggml_custom3_op_t fun, int n_tasks, void *userdata)
    {
        ggml::tensor *tensor = ggml_map_custom3_inplace(ctx->get_ctx(), a, b, c, fun, n_tasks, userdata);
        ctx->cb_op_tensor(tensor);
        return tensor;
    }

    ggml::tensor *ggml::cast_int_to_i64(ComputeContext *ctx, ggml::tensor *a)
    {
        CHATLLM_CHECK((ggml::type_of(a) == ggml::type::GGML_TYPE_I32) || (ggml::type_of(a) == ggml::type::GGML_TYPE_I16));
        std::vector<ggml::tensor *> inputs;
        inputs.push_back(a);

        return custom(ctx, ggml_custom_int_to_i64, GGML_MAX_N_THREADS, nullptr, inputs, ggml::type::GGML_TYPE_I64,
            ggml::get_dim(a, 0), ggml::get_dim(a, 1), ggml::get_dim(a, 2), ggml::get_dim(a, 3));
    }

    ggml::tensor *ggml::custom(ComputeContext *ctx, ggml_custom_op_t fun, int n_tasks, void *userdata, std::vector<ggml::tensor *>inputs, ggml::type type, int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3)
    {
        ggml::tensor *tensor = ggml_custom_4d(ctx->get_ctx(), type, ne0, ne1, ne2, ne3, inputs.data(), (int)inputs.size(), fun, n_tasks, userdata);
        ctx->cb_op_tensor(tensor);
        return tensor;
    }

    ggml::tensor *ggml::merge_patch(ComputeContext *ctx, ggml::tensor *x, const merge_patch_param *param)
    {
        const int64_t kernel_height = param->merge_kernel_size[0];
        const int64_t kernel_width  = param->merge_kernel_size[1];
        const int64_t new_height    = param->grid_h / kernel_height;
        const int64_t new_width     = param->grid_w / kernel_width;

        std::vector<ggml::tensor *> inputs;
        inputs.push_back(x);
        auto reshaped_seq = ggml::custom(ctx, ggml_custom_merge_patch, GGML_N_TASKS_MAX, (void *)param, inputs, ggml::type_of(x),
                            ggml::get_dim(x, 0), kernel_height * kernel_width * new_height * new_width * ggml::get_dim(x, 2), 1, 1);
        return reshaped_seq;
    }

    struct ggml_cgraph *ggml::new_graph_custom(ComputeContext *ctx, size_t size, bool grads)
    {
        return ggml_new_graph_custom(ctx->get_ctx(), size, grads);
    }

    void ggml::build_forward_expand(ComputeContext *ctx, ggml::tensor * tensor)
    {
        ggml_build_forward_expand(ctx->get_cgraph(), tensor);
    }

    void ggml::mul_mat_set_prec(ggml::tensor *a, ggml::prec prec)
    {
        ggml_prec_set_acc(a, prec);
    }

    bool ggml::is_contiguous(const ggml::tensor *tensor)
    {
        return ggml_is_contiguous(tensor);
    }

    bool ggml::is_view(const ggml::tensor *tensor)
    {
        return ggml_is_view(tensor);
    }

    int64_t ggml::nrows(const ggml::tensor *tensor)
    {
        return ggml_nrows(tensor);
    }

    int64_t ggml::nelements(const ggml::tensor *tensor)
    {
        return tensor ? ggml_nelements(tensor) : 0;
    }

    int         BlockParams::num_padding_embeddings      = 0;
    int         BlockParams::max_projected_embedding     = -1;
    bool        BlockParams::OverrideKProjBiased::active = false;
    bool        BlockParams::OverrideKProjBiased::biased = false;
    bool        BlockParams::DisableCache::disabled      = false;
    int         BlockParams::CoreAttentionUseSinks::size = 0;
    int         BlockParams::MoE::num_experts = 0;
    int         BlockParams::MoE::experts_per_tok = 0;
    float       BlockParams::Epsilon::rms_norm = 1e-5f;
    bool        BlockParams::Optimization::speed = true;
    std::vector<std::string> BlockParams::FlashAttention::mode = {"0"};

    void BlockParams::set_padded_embedding_num(int num)
    {
        BlockParams::max_projected_embedding = num;
    }

    BlockParams::PadEmbedding::PadEmbedding(int n, int max)
    {
        n = std::min(n, max);
        if (BlockParams::max_projected_embedding >= 0)
            n = std::min(n, BlockParams::max_projected_embedding);
        BlockParams::num_padding_embeddings = n;
    }

    BlockParams::PadEmbedding::~PadEmbedding(void)
    {
        BlockParams::num_padding_embeddings = 0;
    }

    int BlockParams::get_padded_embedding_num(void)
    {
        return BlockParams::max_projected_embedding > 0 ? BlockParams::max_projected_embedding : BlockParams::num_padding_embeddings;
    }

    BlockParams::OverrideKProjBiased::OverrideKProjBiased(bool biased)
    {
        OverrideKProjBiased::active = true;
        OverrideKProjBiased::biased = biased;
    }
    BlockParams::OverrideKProjBiased::~OverrideKProjBiased()
    {
        OverrideKProjBiased::active = false;
    }

    BlockParams::DisableCache::DisableCache(bool disabled): state(DisableCache::disabled)
    {
        DisableCache::disabled = disabled;
    }

    BlockParams::DisableCache::~DisableCache()
    {
        DisableCache::disabled = state;
    }

    BlockParams::FlashAttention::FlashAttention(const std::string &mode)
    {
        push(mode);
    }

    void BlockParams::FlashAttention::push(const std::string &mode)
    {
        BlockParams::FlashAttention::mode.push_back(mode);
    }

    bool BlockParams::FlashAttention::is_enabled(void)
    {
        const auto &last = mode.back();
        return (last == "1") || (last == "on");
    }

    void BlockParams::FlashAttention::pop(void)
    {
        mode.pop_back();
    }

    std::string BlockParams::FlashAttention::get(void)
    {
        return mode.back();
    }

    bool BlockParams::DisableCache::is_disabled(void)
    {
        return DisableCache::disabled;
    }

    bool BlockParams::OverrideKProjBiased::get(bool biased)
    {
        return OverrideKProjBiased::active ? OverrideKProjBiased::biased : biased;
    }

    BlockParams::CoreAttentionUseSinks::CoreAttentionUseSinks(int size)
    {
        BlockParams::CoreAttentionUseSinks::size = size;
    }

    BlockParams::CoreAttentionUseSinks::~CoreAttentionUseSinks()
    {
        size = 0;
    }

    int BlockParams::CoreAttentionUseSinks::get()
    {
        return size;
    }

    ggml::tensor *Sequential::forward(ComputeContext *ctx, ggml::tensor *input)
    {
        ggml::tensor *output = input;
        for (auto &block : blocks)
        {
            output = block->forward(ctx, output);
        }
        return output;
    }

    ggml::tensor *Sequential::forward(ComputeContext *ctx, ggml::tensor *input, int n_past)
    {
        ggml::tensor *output = input;
        for (auto &block : blocks)
        {
            output = block->forward(ctx, output, n_past);
        }
        return output;
    }

    void Sequential::add_block(Block *block)
    {
        blocks.emplace_back(block);
    }

    void Sequential::add_block(std::unique_ptr<Block> block)
    {
        blocks.push_back(std::move(block));
    }

    int64_t Sequential::get_param_num(bool effective_only) const
    {
        int64_t total = 0;
        for (auto &block : blocks)
            total += block->get_param_num(effective_only);
        return total;
    }

    void Sequential::load(const std::string &path, TensorLoader *loader)
    {
        this->path = path;
        for (size_t i = 0; i < blocks.size(); i++)
        {
            std::string block_path = path + std::to_string(i) + ".";
            auto block = blocks[i].get();
            block->load(block_path, loader);
        }
    }

    ConvBase::ConvBase(InitContext *ctx, int64_t w_ne0, int64_t w_ne1, int64_t w_ne2, int64_t w_ne3,
            int64_t bias_dim)
        : weight(ggml::new_tensor_4d(ctx, ggml::type_fallback(ctx->dtype, w_ne0), w_ne0, w_ne1, w_ne2, w_ne3)),
          bias(bias_dim > 0 ? ggml::new_tensor_1d(ctx, GGML_TYPE_F32, bias_dim) : nullptr)
    {}

    int64_t ConvBase::get_param_num(bool effective_only) const
    {
        int64_t total = ggml::nelements(weight);
        if (bias)
            total += ggml::nelements(bias);
        return total;
    }

    void ConvBase::load(const std::string &path, TensorLoader *loader)
    {
        Block::load(path, loader);
        loader->read_tensor(path + "weight", weight);
        if (bias)
            loader->read_tensor(path + "bias", bias);
    }

    Conv1D::Conv1D(InitContext *ctx, int in_channels, int out_channels, int kernel_size, int stride, int padding,
        int dilation, int groups, bool bias)
      : Conv1D(ctx, in_channels, out_channels, kernel_size, stride, padding, dilation, groups, bias ? out_channels : 0)
    {}

    Conv1D::Conv1D(InitContext *ctx, int in_channels, int out_channels, int kernel_size, int stride, int padding,
        int dilation, int groups, int bias_dim)
     : ConvBase(ctx, kernel_size, in_channels / groups, out_channels, 1, bias_dim),
       in_channels(in_channels),
       out_channels(out_channels),
       kernel_size(kernel_size),
       stride(stride),
       padding(padding),
       dilation(dilation),
       groups(groups)
    {
    }

    void Conv1D::set_pad_same(void)
    {
        pad_same = true;
    }

    void Conv1D::set_pad_mode(PaddingMode mode)
    {
        padding_mode = mode;
    }

    ggml::tensor *Conv1D::forward(ComputeContext *ctx, ggml::tensor *input)
    {
        ggml::tensor *output = nullptr;
        if (groups == 1)
        {
            int padding = this->padding;
            if (pad_same)
            {
                CHATLLM_CHECK(1 == stride) << "only support stride = 1 for pad = 'same'";
                const int l0 = dilation * (kernel_size - 1) / 2;
                const int r0 = dilation * (kernel_size - 1) - l0;
                padding = 0;
                if ((l0 != 0) || (r0 != 0))
                {
                    switch (padding_mode)
                    {
                    case PaddingMode::Zeros:
                        input = ggml::pad(ctx, input, l0, r0);
                        break;
                    case PaddingMode::Reflect:
                        input = ggml::pad_reflect(ctx, input, l0, r0);
                        break;
                    default:
                        CHATLLM_CHECK(false) << "unpported padding_mode: " << padding_mode;
                    }
                }
            }

            if (!ggml::is_contiguous(input))
                input = ggml::cont(ctx, input);

            output = ggml::conv_1d(ctx, weight, input, stride, padding, dilation);
        }
        else if (groups == in_channels)
        {
            if (!ggml::is_contiguous(input))
                input = ggml::cont(ctx, input);
            CHATLLM_CHECK((out_channels % in_channels) == 0) << "not implemented groups: " << groups;
            output = ggml::conv_1d_depthwise(ctx, weight, input, stride, padding, dilation);
        }
        else
        {
            CHATLLM_CHECK(false) << "not implemented groups: " << groups;
        }

        if (bias)
        {
            auto bias_view = ggml::view_2d(ctx, bias, 1, bias->ne[0], ggml::element_size(bias), 0);
            output = ggml::add(ctx, output, bias_view);
        }
        return output;
    }

    Conv2D::Conv2D(InitContext *ctx, int in_channels, int out_channels, int kernel_size, int stride, int padding,
        int dilation, int groups, bool bias)
      : Conv2D(ctx, in_channels, out_channels, kernel_size, kernel_size, stride, stride, padding, padding, dilation, dilation,
               groups, bias ? out_channels : 0)
    {}

    Conv2D::Conv2D(InitContext *ctx, int in_channels, int out_channels, int kernel_size0, int kernel_size1,
               int stride0, int stride1,
               int padding0, int padding1,
               int dilation0, int dilation1,
               int groups, int bias_dim)
     : ConvBase(ctx, kernel_size0, kernel_size1, in_channels / groups, out_channels, bias_dim),
       in_channels(in_channels),
       out_channels(out_channels),
       kernel_size {kernel_size0, kernel_size1},
       stride {stride0, stride1},
       padding {padding0, padding1},
       dilation {dilation0, dilation1},
       groups(groups)
    {
    }

    ggml::tensor *Conv2D::forward(ComputeContext *ctx, ggml::tensor *input)
    {
        ggml::tensor *output = nullptr;
        if (groups == 1)
        {
            output = ggml::conv_2d(ctx, weight, input, stride[0], stride[1], padding[0], padding[1], dilation[0], dilation[1]);
        }
        else if (groups == in_channels)
        {
            CHATLLM_CHECK((out_channels % in_channels) == 0) << "not implemented groups: " << groups;
            output = ggml::conv_2d_depthwise(ctx, weight, input, stride[0], stride[1], padding[0], padding[1], dilation[0], dilation[1]);
        }
        else
        {
            CHATLLM_CHECK(false) << "not implemented groups: " << groups;
        }

        if (bias)
        {
            auto bias_view = ggml::view_3d(ctx, bias, 1, 1, bias->ne[0], ggml::element_size(bias), ggml::element_size(bias), 0);
            output = ggml::add(ctx, output, bias_view);
        }
        return output;
    }

    Conv3D::Conv3D(InitContext *ctx, int in_channels, int out_channels,
               int kernel_size0, int kernel_size1, int kernel_size2,
               int stride0, int stride1, int stride2,
               int padding0, int padding1, int padding2,
               int dilation0, int dilation1, int dilation2,
               int groups, bool bias)
       :
       ConvBase(ctx, kernel_size0 * kernel_size1 * kernel_size2 * in_channels, out_channels, 1, 1, bias ? out_channels : 0),
       in_channels(in_channels),
       out_channels(out_channels),
       kernel_size {kernel_size0, kernel_size1, kernel_size2},
       stride {stride0, stride1, stride2},
       padding {padding0, padding1, padding2},
       dilation {dilation0, dilation1, dilation2},
       groups(groups)
    {}

    ggml::tensor *Conv3D::forward(ComputeContext *ctx, ggml::tensor *input)
    {
        // TODO:
        return nullptr;
    }

    ConvTransposed1D::ConvTransposed1D(InitContext *ctx, int in_channels, int out_channels, int kernel_size, int stride, int padding,
        int output_padding, int dilation, int groups, bool bias)
        : Conv1D(ctx, out_channels, in_channels, kernel_size, stride, padding, dilation, groups, bias ? out_channels : 0),
          output_padding(output_padding)
    {}

    ggml::tensor *ConvTransposed1D::forward(ComputeContext *ctx, ggml::tensor *input)
    {
        // TODO: Optimization needed.
        // `ggml::conv_transposed_1d` is not fully functional. So we do it manually for some configurations.
        input = ggml::is_contiguous(input) ? input : ggml::cont(ctx, input);
        ggml::tensor *output = nullptr;
        if ((padding == 0) && (output_padding == 0) && (dilation == 1) && (groups == 1))
        {
            output = ggml::conv_transposed_1d(ctx, weight, input, stride, 0, 1);
        }
        else if (groups == 1)
        {
            int p = (kernel_size - 1) * (dilation + 1) / 2 - padding;
            CHATLLM_CHECK(output_padding == 0) << "unsupported: output_padding = " << output_padding;

            ggml::tensor *fract_input = input;
            if (stride > 1)
            {
                CHATLLM_CHECK(ggml::get_dim(input, 3) == 1);
                auto view = ggml::reshape_4d(ctx, input, 1, ggml::get_dim(input, 0), ggml::get_dim(input, 1), ggml::get_dim(input, 2));
                auto zeros = ggml::new_tensor_4d(ctx, ggml::type_of(view), stride - 1, ggml::get_dim(input, 0), ggml::get_dim(input, 1), ggml::get_dim(input, 2));
                zeros = ggml::scale_inplace(ctx, zeros, 0.0);
				fract_input = ggml::concat(ctx, view, zeros, 0); // [stride, w[0], w[1], w[2]]

				fract_input = ggml::view_3d(ctx, fract_input, stride * (ggml::get_dim(input, 0) - 1) + 1, ggml::get_dim(input, 1), ggml::get_dim(input, 2),
                    ggml::element_size(input) * stride * ggml::get_dim(input, 0),
                    ggml::element_size(input) * stride * ggml::get_dim(input, 0) * ggml::get_dim(input, 1),
                    0);
                fract_input = ggml::cont(ctx, fract_input);
            }

            auto view = ggml::permute(ctx, weight, 0, 2, 1, 3);
            view =  ggml::flip(ctx, view, 0);

            output = ggml::conv_1d(ctx, view, fract_input, 1, p, 1);
        }
        else
        {
            CHATLLM_CHECK(false) << "not implemented groups: " << groups;
        }

		if (bias)
		{
			auto bias_view = ggml::view_2d(ctx, bias, 1, bias->ne[0], ggml::element_size(bias), 0);
			output = ggml::add(ctx, output, bias_view);
		}
        return output;
    }

    ggml::tensor *Unary::forward(ComputeContext *ctx, ggml::tensor *input)
    {
        switch (op)
        {
        case Op::Sin:
            return ggml::sin(ctx, input);
        case Op::Cos:
            return ggml::cos(ctx, input);
        case Op::Square:
            return ggml::square(ctx, input);
        case Op::Sqrt:
            return ggml::sqrt(ctx, input);
        case Op::Log:
            return ggml::log(ctx, input);
        case Op::Tanh:
            return ggml::tanh(ctx, input);
        default:
            CHATLLM_CHECK(false) << "not implemented unary op: " << op;
            return nullptr;
        }
    }

    ggml::tensor *Unary::forward(ComputeContext *ctx, ggml::tensor *input, int n_past)
    {
        return forward(ctx, input);
    }

    ggml::tensor *Embedding::forward(ComputeContext *ctx, ggml::tensor *input)
    {
        ggml::tensor *output;

        if (ggml::type::GGML_TYPE_I32 == ggml::type_of(input))
        {
            CHATLLM_CHECK(ggml::n_dims(input) <= 3);

            // ggml won't be happy if we flatten a already 1-dim tensor: it won't assigned backend if this is the very first op in the graph
            ggml::tensor *flattend = ggml::n_dims(input) > 1 ? ggml::flatten(ctx, input) : input;

            // some backends (e.g. Vulkan) complains if `ids` are a view with offsets
            flattend = ggml::is_view(flattend) ? ggml::dup(ctx, flattend) : flattend;

            output = ggml::get_rows(ctx, weight, flattend);
            output = ggml::reshape(ctx, output, ggml::get_dim(output, 0),
                ggml::get_dim(input, 0), ggml::get_dim(input, 1), ggml::get_dim(input, 2));
        }
        else
        {
            // fot tie lm head
            ggml::tensor *w = weight;
            if (num_padded_embeddings > 0)
            {
                w = ggml::view_2d(ctx, weight, ggml::get_dim(weight, 0), num_embeddings, ggml::row_size(ggml::type_of(weight), ggml::get_dim(weight, 0)), 0);
            }
            output = ggml::mul_mat(ctx, w, input);
        }
        return output;
    }

    ggml::tensor *Embedding::forward(ComputeContext *ctx, ggml::tensor *input, int n_past)
    {
        return forward(ctx, input);
    }

    void Embedding::load(const std::string &path, TensorLoader *loader)
    {
        Block::load(path, loader);
        loader->read_tensor(path + "weight", weight, num_padded_embeddings > 0);
    }

    size_t Embedding::get_base_nbytes(void)
    {
        ggml::tensor t;
        int64_t ne[2] = {ggml::get_dim(weight, 0), num_embeddings};
        ggml::init_tensor(&t, ggml::type_of(weight), 2, ne);
        return ggml::nbytes(&t);
    }

    ggml::tensor *RobertaEmbedding::forward(ComputeContext *ctx, ggml::tensor *input)
    {
        int qlen = (int)input->ne[0];

        ggml::tensor *idx = ggml::view_1d(ctx, indices, qlen, 0);

        ggml::tensor *output1 = ggml::get_rows(ctx, word_weight, input);
        ggml::tensor *output2 = ggml::get_rows(ctx, position_weight, idx);

        ggml::tensor *output = ggml::add_inplace(ctx, output1, output2);

        output = ln.forward(ctx, output);
        return output;
    }

    void RobertaEmbedding::load(const std::string &path, TensorLoader *loader)
    {
        Block::load(path, loader);
        loader->read_tensor(path + "word_embeddings.weight", word_weight);
        loader->read_tensor(path + "position_embeddings.weight", position_weight);
        ln.load(path + "ln.", loader);
    }

    ggml::tensor *Linear::forward(ComputeContext *ctx, ggml::tensor *input)
    {
        // input: [seqlen, in_features]
        if (do_clip)
        {
            input = ggml::clamp(ctx, input, clip_input[0], clip_input[1]);
        }
        ggml::tensor *output = ggml::mul_mat(ctx, weight, input); // [seqlen, out_features]
        ggml::mul_mat_set_prec(output, prec);
        if (bias)
        {
            output = ggml::add_inplace(ctx, output, bias);
        }
        if (do_clip)
        {
            output = ggml::clamp(ctx, output, clip_output[0], clip_output[1]);
        }
        return output;
    }

    void Linear::load(const std::string &path, TensorLoader *loader)
    {
        loader->read_tensor(path + "weight", weight);
        if (bias)
            loader->read_tensor(path + "bias", bias);
        if (do_clip)
        {
            loader->read_scaler(path + "input_min",  &clip_input[0]);
            loader->read_scaler(path + "input_max",  &clip_input[1]);
            loader->read_scaler(path + "output_min", &clip_output[0]);
            loader->read_scaler(path + "output_max", &clip_output[1]);
        }
    }

    ggml::tensor *MultiLinear::forward(ComputeContext *ctx, ggml::tensor *input, ggml::tensor *selected)
    {
        ggml::tensor *r = ggml::mul_mat_id(ctx, weight, input, selected);
        if (bias)
            r = ggml::add_id(ctx, r, bias, selected);
        return r;
    }

    ggml::tensor *GroupNorm::forward(ComputeContext *ctx, ggml::tensor *input)
    {
        ggml::tensor *output = nullptr;

        // input: [seqlen, normalized_shape]

        if (inplace)
        {
            if (num_groups == ggml::get_dim(weight, 0))
            {
                output = ggml::norm_inplace(ctx, input, eps);
                output = ggml::mul_inplace(ctx, output, weight);
                if (bias)
                {
                    output = ggml::add_inplace(ctx, output, bias);
                }
            }
            else
            {
                output = ggml::group_norm_inplace(ctx, input, num_groups, eps);
                auto weight_view = ggml::reshape(ctx, weight, 1, 1, ggml::get_dim(weight, 0));
                output = ggml::mul_inplace(ctx, output, weight_view);
                if (bias)
                {
                    auto bias_view = ggml::reshape(ctx, bias, 1, 1, ggml::get_dim(bias, 0));
                    output = ggml::add_inplace(ctx, output, bias_view);
                }
            }
        }
        else
        {
            if (num_groups == ggml::get_dim(weight, 0))
            {
                output = ggml::norm(ctx, input, eps);
                output = ggml::mul(ctx, output, weight);
                if (bias)
                {
                    output = ggml::add(ctx, output, bias);
                }
            }
            else
            {
                output = ggml::group_norm(ctx, input, num_groups, eps);
                auto weight_view = ggml::reshape(ctx, weight, 1, 1, ggml::get_dim(weight, 0));
                output = ggml::mul(ctx, output, weight_view);
                if (bias)
                {
                    auto bias_view = ggml::reshape(ctx, bias, 1, 1, ggml::get_dim(bias, 0));
                    output = ggml::add(ctx, output, bias_view);
                }
            }
        }

        return output;
    }

    void GroupNorm::load(const std::string &path, TensorLoader *loader)
    {
        Block::load(path, loader);
        loader->read_tensor(path + "weight", weight);
        if (bias) loader->read_tensor(path + "bias", bias);
    }

    ggml::tensor *RMSNorm::forward(ComputeContext *ctx, ggml::tensor *input)
    {
        if (!ggml::is_contiguous(input) && !inplace)
        {
            input = ggml::cont(ctx, input);
        }
        ggml::tensor *output = inplace ? ggml::rms_norm_inplace(ctx, input, eps) : ggml::rms_norm(ctx, input, eps);
        output = weight ? (inplace ? ggml::mul_inplace(ctx, output, weight) : ggml::mul(ctx, output, weight)) : output;
        return output;
    }

    void RMSNorm::load(const std::string &path, TensorLoader *loader)
    {
        Block::load(path, loader);
        if (weight) loader->read_tensor(path + "weight", weight);
    }

    void RMSNormWeightPlus1::load(const std::string &path, TensorLoader *loader)
    {
        RMSNorm::load(path, loader);
        loader->map_tensor_element(weight, [](float v) { return v + 1.0f; });
    }

    ggml::tensor *L2Norm::forward(ComputeContext *ctx, ggml::tensor *input)
    {
        ggml::tensor *output = inplace ? ggml::rms_norm_inplace(ctx, input, eps) : ggml::rms_norm(ctx, input, eps);
        return output;
    }

    FIR2::FIR2(InitContext *ctx, int dim, int hidden_size)
        : weight(ggml::new_tensor_2d(ctx, GGML_TYPE_F32, 2, dim)),
          x0(ggml::new_tensor_1d(ctx, GGML_TYPE_F32, hidden_size)),
          dim(dim)
    {
        ctx->get_allocator()->alloc(x0);
    }

    ggml::tensor *FIR2::forward(ComputeContext *ctx, ggml::tensor *input, int n_past)
    {
        auto last_x = x0;
        if (n_past == 0)
        {
            last_x = ggml::scale_inplace(ctx, x0, 0.0f);
            ggml::build_forward_expand(ctx, last_x);
        }

        last_x = ggml::reshape_4d(ctx, last_x, input->ne[0], input->ne[1], input->ne[2], input->ne[3]);

        CHATLLM_CHECK(input->ne[1] == dim) << "ne[1] must == dim: " << input->ne[1] << ", " << dim;

        auto w0 = ggml::view_2d(ctx, weight, 1, dim, 2 * ggml::element_size(weight), 0);
        auto w1 = ggml::view_2d(ctx, weight, 1, dim, 2 * ggml::element_size(weight), ggml::element_size(weight));
        auto x0w = ggml::mul(ctx, last_x, w0);
        auto x1w = ggml::mul(ctx, input, w1);

        auto r = ggml::add(ctx, x0w, x1w);

        ggml::build_forward_expand(ctx, r);

        {
            last_x = ggml::cpy(ctx, input, last_x);
            ggml::build_forward_expand(ctx, last_x);
        }

        return r;
    }

    void FIR2::load(const std::string &path, TensorLoader *loader)
    {
        Block::load(path, loader);
        loader->read_tensor(path, weight);
    }

    ggml::tensor *RobertaPooler::forward(ComputeContext *ctx, ggml::tensor *hidden_states)
    {
        int hidden_size = (int)hidden_states->ne[0];

        // We "pool" the model by simply taking the hidden state corresponding to the first token.
        ggml::tensor *first_token_tensor = ggml::view_2d(ctx, hidden_states, hidden_size, 1,
                                                      hidden_size * ggml::element_size(hidden_states), 0);
        ggml::tensor *output = dense.forward(ctx, first_token_tensor);
        output = ggml::act(ctx, act, output);
        return output;
    }

    void RobertaPooler::load(const std::string &path, TensorLoader *loader)
    {
        Block::load(path, loader);
        dense.load(path + "dense.", loader);
    }

    ggml::tensor *RobertaClassificationHead::forward(ComputeContext *ctx, ggml::tensor *hidden_states)
    {
        int hidden_size = (int)hidden_states->ne[0];

        // We "pool" the model by simply taking the hidden state corresponding to the first token.
        ggml::tensor *first_token_tensor = ggml::view_2d(ctx, hidden_states, hidden_size, 1,
                                                      hidden_size * ggml::element_size(hidden_states), 0);
        ggml::tensor *output = dense.forward(ctx, first_token_tensor);
        output = ggml::act(ctx, act, output);
        output = out_proj.forward(ctx, output);
        output = ggml::sigmoid(ctx, output);
        return output;
    }

    void RobertaClassificationHead::load(const std::string &path, TensorLoader *loader)
    {
        Block::load(path, loader);
        dense.load(path + "dense.", loader);
        out_proj.load(path + "out_proj.", loader);
    }

    ggml::tensor *BCEFinalNorm::forward(ComputeContext *ctx, ggml::tensor *hidden_states)
    {
        int hidden_size = (int)hidden_states->ne[0];
        ggml::tensor *first_token_tensor = ggml::view_1d(ctx, hidden_states, hidden_size, 0);
        ggml::tensor *output = ggml::simple_norm(ctx, first_token_tensor, eps);
        return output;
    }

    void MiniCPMMeanPooling::set_max_length(InitContext *ctx, int max_length)
    {
        std::vector<float> v_pos(max_length);
        pos = ggml::new_tensor_1d(ctx, GGML_TYPE_F32, max_length);
        ctx->get_allocator()->alloc(pos);
        fill_pos_vector(ctx, v_pos, pos, 1, max_length);
    }

    ggml::tensor *MiniCPMMeanPooling::forward(ComputeContext *ctx, ggml::tensor *hidden_states)
    {
        const int qlen = (int)hidden_states->ne[1];
        ggml::tensor *one_based_pos = ggml::view_1d(ctx, pos, qlen, ggml::element_size(pos));

        ggml::tensor *output = RMSNorm::forward(ctx, hidden_states);

        output = ggml::transpose(ctx, output);
        output = ggml::cont(ctx, output);
        output = ggml::mul(ctx, output, one_based_pos);
        output = ggml::mean(ctx, output);
        output = ggml::transpose(ctx, output);
        output = ggml::simple_norm(ctx, output, eps);
        return output;
    }

    void fill_pos_vector(ComputeContext *ctx, std::vector<int> &v_pos, ggml::tensor *pos, int n_past, int qlen)
    {
        for (int i = 0; i < qlen; i++)
            v_pos[i] = n_past + i;
        pos->ne[0] = qlen;
        Backend::write_tensor_data(pos, v_pos.data(), 0, qlen * sizeof(v_pos[0]));
    }

    void fill_pos_vector(ComputeContext *ctx, std::vector<float> &v_pos, ggml::tensor *pos, int n_past, int qlen)
    {
        for (int i = 0; i < qlen; i++)
            v_pos[i] = (float)(n_past + i);
        pos->ne[0] = qlen;
        Backend::write_tensor_data(pos, v_pos.data(), 0, qlen * sizeof(v_pos[0]));
    }

    ggml::tensor *GLMSelfAttention::apply_pos_embedding_k(ComputeContext *ctx, ggml::tensor *k, int hidden_size, int qlen, ggml::tensor * past) const
    {
        return ggml::map_custom2_inplace(ctx, k, past, ggml_compute_forward_chatglm1_rope, GGML_N_TASKS_MAX, (void *)this);    // [qlen, heads, head_size]
    }
    ggml::tensor *GLMSelfAttention::apply_pos_embedding_q(ComputeContext *ctx, ggml::tensor *q, int hidden_size, int qlen, ggml::tensor * past) const
    {
        return ggml::map_custom2_inplace(ctx, q, past, ggml_compute_forward_chatglm1_rope, GGML_N_TASKS_MAX, (void *)this);    // [qlen, heads, head_size]
    }

    ggml::tensor *GLMBlock::forward(ComputeContext *ctx, ggml::tensor *hidden_states, int n_past)
    {
        float alpha = sqrtf(2.f * (float)num_hidden_layers);

        ggml::tensor *attn_input = input_layernorm.forward(ctx, hidden_states);
        ggml::tensor *attn_output = attention.forward(ctx, attn_input, n_past);
        ggml::build_forward_expand(ctx, attn_output);
        hidden_states =
            ggml::add_inplace(ctx, ggml::scale_inplace(ctx, attn_input, alpha), attn_output);

        ggml::tensor *mlp_input = post_attention_layernorm.forward(ctx, hidden_states);
        ggml::tensor *mlp_output = mlp.forward(ctx, mlp_input);
        ggml::build_forward_expand(ctx, mlp_output);
        ggml::tensor *output =
            ggml::add_inplace(ctx, ggml::scale_inplace(ctx, mlp_input, alpha), mlp_output);
        return output;
    }

    ggml::tensor *BaseConsolidatedQKVAttention::forward(ComputeContext *ctx, ggml::tensor *hidden_states, int n_past)
    {
        const int hidden_size = (int)hidden_states->ne[0];
        const int qlen = (int)hidden_states->ne[1];
        const int head_size = hidden_size / num_attention_heads;

        before_forward(ctx, n_past, qlen);

        ggml::tensor *qkv = query_key_value.forward(ctx, hidden_states); // [qlen, hidden + 2 * kv_hidden]

        ggml::tensor *tmpv =
            ggml::view_2d(ctx, qkv, head_size * num_kv_heads, qlen,
                        qkv->nb[1],
                        head_size * (num_attention_heads + num_kv_heads) * ggml::element_size(qkv)); // [qlen, kv_hidden]

        ggml::tensor *key_layer =
            ggml::view_3d(ctx, qkv, head_size, num_kv_heads, qlen, head_size * ggml::element_size(qkv),
                         qkv->nb[1], hidden_size * ggml::element_size(qkv)); // [qlen, kv_heads, head_size]

        ggml::tensor *query_layer =
            ggml::view_3d(ctx, qkv, head_size, num_attention_heads, qlen, head_size * ggml::element_size(qkv),
                         qkv->nb[1], 0); // [qlen, heads, head_size]

        ggml::tensor *scores = cross_attention_3d(ctx, hidden_size, n_past, qlen, query_layer, key_layer, tmpv);

        ggml::tensor *attn_output = dense.forward(ctx, scores);
        return attn_output;
    }

    void BaseConsolidatedQKVAttention::load(const std::string &path, TensorLoader *loader)
    {
        Block::load(path, loader);
        query_key_value.load(path + "query_key_value.", loader);
        dense.load(path + "dense.", loader);
    }

    ggml::tensor *GLM2MLP::forward(ComputeContext *ctx, ggml::tensor *hidden_states)
    {
        ggml::tensor *output = dense_h_to_4h.forward(ctx, hidden_states);

        // swiglu activation
        ggml::tensor *x0 = ggml::view_2d(ctx, output, output->ne[0] / 2, output->ne[1], output->nb[1], 0);
        ggml::tensor *x1 = ggml::view_2d(ctx, output, output->ne[0] / 2, output->ne[1], output->nb[1],
                                       output->ne[0] / 2 * ggml::element_size(output));
        output = ggml::mul(ctx, ggml::act(ctx, ActFunc::SILU, ggml::cont(ctx, x0)), x1);

        output = dense_4h_to_h.forward(ctx, output);
        return output;
    }

    ggml::tensor *TheMLP::forward(ComputeContext *ctx, ggml::tensor *hidden_states)
    {
        ggml::tensor *intermediate = fc0.forward(ctx, hidden_states);
        intermediate = ggml::act(ctx, act, intermediate);
        ggml::tensor *output = fc1.forward(ctx, intermediate);
        return output;
    }

    void TheMLP::set_prec(ggml::prec prec)
    {
        Block::set_prec(prec);
        fc0.set_prec(prec);
        fc1.set_prec(prec);
    }

    void TheMLP::load(const std::string &path, TensorLoader *loader)
    {
        Block::load(path, loader);
        fc0.load(path + "fc0.", loader);
        fc1.load(path + "fc1.", loader);
    }

    ggml::tensor *BaseMLP::forward(ComputeContext *ctx, ggml::tensor *hidden_states)
    {
        ggml::tensor *act = ggml::act(ctx, this->act, gate_proj.forward(ctx, hidden_states));
        ggml::tensor *proj = up_proj.forward(ctx, hidden_states);

        ggml::tensor *output = ggml::mul_inplace(ctx, act, proj);
        output = down_proj.forward(ctx, output);
        return output;
    }

    void BaseMLP::load(const std::string &path, TensorLoader *loader)
    {
        Block::load(path, loader);
        up_proj.load(path + "up_proj.", loader);
        down_proj.load(path + "down_proj.", loader);
        gate_proj.load(path + "gate_proj.", loader);
    }

    void CoreAttention::load(const std::string &path, TensorLoader *loader)
    {
        Block::load(path, loader);
        if (sinks) loader->read_tensor(path + "sinks", sinks);
    }

    ggml::tensor *CoreAttention::attn_scores_to_probs(ComputeContext *ctx, int hidden_size, const int n_past, const int qlen,
        ggml::tensor *attn_scores)
    {
        const int head_size = hidden_size / num_attention_heads;

        if (attn_scaling)
        {
            if (attn_scaling_factor > 0)
                attn_scores = ggml::scale(ctx, attn_scores, attn_scaling_factor);
            else
                attn_scores = ggml::scale(ctx, attn_scores, 1.f / sqrtf((float)head_size));
        }

        if (attn_scores_pp)
            attn_scores = attn_scores_pp->forward(ctx, attn_scores);

        attn_scores = apply_pos_embedding_kq(ctx, attn_scores, hidden_size, qlen, pos);

        // attn_masked = mask_past(attn_scores)
        // attn_probs = soft_max(attn_masked)
        ggml::tensor * attn_probs = nullptr;
        if (mask)
        {
            attn_probs = ggml::soft_max_ext(ctx, attn_scores, mask, 1.0f, 0.0f);
        }
        else
        {
            if (nullptr == rt_mask)
            {
                ggml::tensor * attn_masked = causal ? ggml::diag_mask_inf(ctx, attn_scores, n_past)
                                                    : attn_scores;
                attn_probs = ggml::soft_max(ctx, attn_masked);
            }
            else
                attn_probs = ggml::soft_max_ext(ctx, attn_scores, rt_mask, 1.0f, 0.0f);
        }

        ggml::soft_max_attach_sinks(attn_probs, sinks);

        return attn_probs;
    }

    ggml::tensor *CoreAttention::calc_attn_scores(ComputeContext *ctx, int hidden_size, const int n_past, const int qlen,
        ggml::tensor *key_layer, ggml::tensor *query_layer, ggml::tensor *value_layer)
    {
        // note auto-broadcasting in ggml_mul_mat for `repeat > 1`
        ggml::tensor *attn_scores = ggml::mul_mat(ctx, key_layer, query_layer); // [heads, qlen, klen]

        // default to F32 here
        ggml::mul_mat_set_prec(attn_scores, GGML_PREC_F32);

        // attn_probs = soft_max(attn_masked)
        ggml::tensor * attn_probs = attn_scores_to_probs(ctx, hidden_size, n_past, qlen, attn_scores);

        ggml::tensor *context_layer = ggml::mul_mat(ctx, value_layer, attn_probs); // [heads, qlen, head_size]
        context_layer = ggml::permute(ctx, context_layer, 0, 2, 1, 3);
        context_layer = ggml::cont(ctx, context_layer);
        last_attn_scores = ggml::reshape_3d(ctx,
            context_layer,
            hidden_size, qlen, ggml::get_dim(context_layer, 3));

        return last_attn_scores;
    }

    ggml::tensor *CoreAttention::get_shaped_v_from_cache(ComputeContext *ctx, const int hidden_size, const int n_past, const int qlen, VShapeFromCache shape)
    {
        auto v = get_v_from_cache(ctx, hidden_size, n_past, qlen);
        if (v_shape == shape)
            return v;

        switch (v_shape)
        {
        case VShapeFromCache::Len_HeadSize_Heads_Batch:
        case VShapeFromCache::HeadSize_Len_Heads_Batch:
            {
                v = ggml::transpose(ctx, v);
                v = ggml::cont     (ctx, v);
                return v;
            }
            break;
        default:
            CHATLLM_CHECK(false);
            return nullptr;
        }
    }

    void CoreAttention::before_eval(ComputeContext *ctx)
    {
        if (nullptr == rt_mask) return;

        CHATLLM_CHECK(ggml::type_of(rt_mask) == ggml::type::GGML_TYPE_F16);

        const int64_t n_kv = ggml::get_dim(rt_mask, 0);
        const int64_t qlen = ggml::get_dim(rt_mask, 1);
        const int64_t n_past = n_kv - qlen;
        const int64_t n_batch = ggml::get_dim(rt_mask, 2);
        std::vector<float> v_mask;
        v_mask.resize(n_kv * qlen);

        for (int64_t j = 0; j < qlen; j++)
        {
            for (int64_t i = 1 + j + n_past; i < n_kv; i++)
            {
                v_mask[n_kv * j + i] = - INFINITY;
            }
        }

        std::vector<uint16_t> v_mask_f16;
        v_mask_f16.resize(ggml::nelements(rt_mask));

        ggml::from_float(ggml::type_of(rt_mask), v_mask.data(), v_mask_f16.data(), 1, ggml::nelements(rt_mask));

        auto *p1 = v_mask_f16.data() + n_kv * qlen;
        for (int64_t b = 1; b < n_batch; b++, p1 += n_kv * qlen)
        {
            memcpy(p1, v_mask_f16.data(), n_kv * qlen * sizeof(p1[0]));
        }

        Backend::write_tensor_data(rt_mask, v_mask_f16.data());
    }

    ggml::tensor *CoreAttention::cross_attention_after_pe(ComputeContext *ctx, const int hidden_size, const int n_past, const int qlen,
                                             ggml::tensor *query_layer, ggml::tensor *key_layer, ggml::tensor *v)
    {
        ggml::tensor *attn_scores = nullptr;
        const int head_size = hidden_size / num_attention_heads;

        if (!attn_scaling)
            query_layer = ggml::scale(ctx, query_layer, 1.f / sqrtf((float)head_size));

        // store key and value to memory
        save_to_cache(ctx, n_past, qlen, key_layer, v);
        query_layer = ggml::permute(ctx, query_layer, 0, 2, 1, 3);                     // [heads, qlen, head_size]
        key_layer = get_k_from_cache(ctx, hidden_size, n_past, qlen);

        if (use_flash_attn)
        {
            float scale = 1.0f;
            rt_mask = nullptr;

            if (attn_scaling)
            {
                scale = attn_scaling_factor > 0 ? attn_scaling_factor : 1.f / sqrtf((float)head_size);
            }

            if (causal && (nullptr == mask))
            {
                rt_mask = ggml::new_tensor_3d(ctx, ggml::type::GGML_TYPE_F16, n_past + qlen, qlen, ggml::get_dim(query_layer, 3));
                ggml::set_input(rt_mask);
            }

            ggml::tensor * value_layer = get_shaped_v_from_cache(ctx, hidden_size, n_past, qlen, VShapeFromCache::HeadSize_Len_Heads_Batch);

            attn_scores = ggml::flash_attention(ctx, query_layer, key_layer, value_layer, mask ? mask : rt_mask, scale);

            // [n_embd_v, n_head,  qlen, batch] -> [hidden_size, qlen, batch]
            attn_scores = ggml::reshape_3d(ctx, attn_scores, hidden_size, ggml::get_dim(attn_scores, 2), ggml::get_dim(attn_scores, 3));
        }
        else
        {
            ggml::tensor * value_layer = get_shaped_v_from_cache(ctx, hidden_size, n_past, qlen, VShapeFromCache::Len_HeadSize_Heads_Batch);

            attn_scores = calc_attn_scores(ctx, hidden_size, n_past, qlen, key_layer, query_layer, value_layer);
        }

        return attn_scores;
    }

    ggml::tensor *CoreAttention::cross_attention_3d(ComputeContext *ctx, const int hidden_size, const int n_past, const int qlen,
                                             ggml::tensor *query_layer, ggml::tensor *key_layer, ggml::tensor *v)
    {
        // [qlen, heads, head_size]
        key_layer = apply_pos_embedding_k(ctx, key_layer, hidden_size, qlen, pos);

        // [qlen, heads, head_size]
        query_layer = apply_pos_embedding_q(ctx, query_layer, hidden_size, qlen, pos);

        ggml::tensor *attn_scores = cross_attention_after_pe(ctx, hidden_size, n_past, qlen, query_layer, key_layer, v);

        return attn_scores;
    }

    ggml::tensor *CoreAttention::cross_attention(ComputeContext *ctx, const int hidden_size, const int n_past, const int qlen,
                                             ggml::tensor *q, ggml::tensor *k, ggml::tensor *v)
    {
        const int head_size = hidden_size / num_attention_heads;
        const int batch_size = ggml::get_dim(k, 2);

        // [qlen, heads, head_size]
        ggml::tensor * key_layer = ggml::reshape_4d(ctx, k, head_size, num_kv_heads, qlen, batch_size);
        key_layer = apply_pos_embedding_k(ctx, key_layer, hidden_size, qlen, pos);

        // [qlen, heads, head_size]
        ggml::tensor * query_layer = ggml::reshape_4d(ctx, q, head_size, num_attention_heads, qlen, batch_size);
        query_layer = apply_pos_embedding_q(ctx, query_layer, hidden_size, qlen, pos);

        ggml::tensor *attn_scores = cross_attention_after_pe(ctx, hidden_size, n_past, qlen, query_layer, key_layer, v);

        return attn_scores;
    }

    LMBlock1Forward::LMBlock1Forward(Block *input_norm, Block *attention, Block *post_norm, Block *mlp, int id, float scale_depth):
        id(id),
        scale_depth(scale_depth),
        input_layernorm(input_norm),
        attention(attention),
        post_attention_layernorm(post_norm),
        mlp(mlp)
    {}

    void LMBlock1Forward::set_attn_scaling(ggml::tensor *weight)
    {
        attn_scale = weight;
    }

    void LMBlock1Forward::set_mlp_scaling(ggml::tensor *weight)
    {
        mlp_scale = weight;
    }

    ggml::tensor *LMBlock1Forward::forward(ComputeContext *ctx, ggml::tensor *hidden_states, int n_past)
    {
        ggml::tensor *residual = hidden_states;

        hidden_states = input_layernorm->forward(ctx, hidden_states);
        hidden_states = attention->forward(ctx, hidden_states, n_past);
        if (id == 0)
        {
            //inspect_tensor(hidden_states, "attention");
        }

        if (attn_scale)
        {
            hidden_states = ggml::mul(ctx, hidden_states, attn_scale);
        }
        else if (scale_depth > 0.0f)
        {
            hidden_states = ggml::scale(ctx, hidden_states, scale_depth);
        }
        else;

        hidden_states = ggml::add(ctx, hidden_states, residual);
        residual = hidden_states;

        hidden_states = post_attention_layernorm->forward(ctx, hidden_states);
        last_result_post_attn_norm = hidden_states;

        hidden_states = mlp->forward(ctx, hidden_states);

        if (attn_scale)
        {
            hidden_states = ggml::mul(ctx, hidden_states, mlp_scale);
        }
        else if (scale_depth > 0.0f)
        {
            hidden_states = ggml::scale(ctx, hidden_states, scale_depth);
        }
        else;

        hidden_states = ggml::add(ctx, hidden_states, residual);

        return hidden_states;
    }

    ggml::tensor *LMBlock1Forward::forward(ComputeContext *ctx, ggml::tensor *hidden_states, ggml::tensor *hidden_states2, int n_past)
    {
        ggml::tensor *residual = hidden_states;

        hidden_states = input_layernorm->forward(ctx, hidden_states);
        hidden_states = attention->forward(ctx, hidden_states, n_past);
        if (id == 0)
        {
            //inspect_tensor(hidden_states, "attention");
        }

        if (scale_depth > 0.0f)
        {
            hidden_states = ggml::scale(ctx, hidden_states, scale_depth);
        }

        hidden_states = ggml::add(ctx, hidden_states, residual);
        residual = hidden_states;

        hidden_states = post_attention_layernorm->forward(ctx, hidden_states);
        last_result_post_attn_norm = hidden_states;

        hidden_states = mlp->forward(ctx, hidden_states, hidden_states2);

        if (scale_depth > 0.0f)
        {
            hidden_states = ggml::scale(ctx, hidden_states, scale_depth);
        }

        hidden_states = ggml::add(ctx, hidden_states, residual);

        return hidden_states;
    }

    LMBlock4Forward::LMBlock4Forward(Block *pre_attention_layernorm,
                    Block *attention,
                    Block *post_attention_layernorm,
                    Block *pre_mlp_layernorm,
                    Block *mlp,
                    Block *post_mlp_layernorm,
                    int id):
        id(id),
        pre_attention_layernorm(pre_attention_layernorm),
        attention(attention),
        post_attention_layernorm(post_attention_layernorm),
        pre_mlp_layernorm(pre_mlp_layernorm),
        mlp(mlp),
        post_mlp_layernorm(post_mlp_layernorm)
    {}

    ggml::tensor *LMBlock4Forward::forward(ComputeContext *ctx, ggml::tensor *hidden_states, int n_past)
    {
        ggml::tensor *residual = hidden_states;

        hidden_states = pre_attention_layernorm->forward(ctx, hidden_states);
        hidden_states = attention->forward(ctx, hidden_states, n_past);
        hidden_states = post_attention_layernorm->forward(ctx, hidden_states);

        hidden_states = ggml::add(ctx, residual, hidden_states);
        residual = hidden_states;

        hidden_states = pre_mlp_layernorm->forward(ctx, hidden_states);
        hidden_states = mlp->forward(ctx, hidden_states);
        hidden_states = post_mlp_layernorm->forward(ctx, hidden_states);

        hidden_states = ggml::add(ctx, residual, hidden_states);

        return hidden_states;
    }

    int64_t LMBlock4Forward::get_param_num(bool effective_only)
    {
        int64_t r = 0;
        r += pre_attention_layernorm->get_param_num(effective_only);
        r += post_attention_layernorm->get_param_num(effective_only);
        r += pre_mlp_layernorm->get_param_num(effective_only);
        r += mlp->get_param_num(effective_only);
        r += post_mlp_layernorm->get_param_num(effective_only);
        return r;
    }

    void LMBlock4Forward::set_id(int id)
    {
        pre_attention_layernorm->set_id(id);
        post_attention_layernorm->set_id(id);
        pre_mlp_layernorm->set_id(id);
        mlp->set_id(id);
        post_mlp_layernorm->set_id(id);
    }

    void LMBlock4Forward::load(const std::string &path, TensorLoader *loader)
    {
        pre_attention_layernorm->load(path + "pre_attention_layernorm.", loader);
        post_attention_layernorm->load(path + "post_attention_layernorm.", loader);
        pre_mlp_layernorm->load(path + "pre_mlp_layernorm.", loader);
        mlp->load(path + "mlp.", loader);
        post_mlp_layernorm->load(path + "post_mlp_layernorm.", loader);
    }

    BaseTensorPosHelper::BaseTensorPosHelper(int max_length)
        : max_length(max_length)
    {}

    ggml::tensor * BaseTensorPosHelper::allocate_pos_tensor(InitContext *ctx)
    {
        ggml::tensor *r = ggml::new_tensor_1d(ctx, GGML_TYPE_I32, max_length);
        v_pos.resize(max_length);
        ctx->get_allocator()->alloc(r);
        return r;
    }

    void BaseTensorPosHelper::prepare_pos_tensor(ComputeContext *ctx, ggml::tensor *pos, const int n_past, const int qlen)
    {
        fill_pos_vector(ctx, v_pos, pos, n_past, qlen);
    }

    void TensorPosHelperParam::set(BaseTensorPosHelper *helper)
    {
        TensorPosHelperParam::helper = helper;
    }

    BaseTensorPosHelper *TensorPosHelperParam::get(int max_length)
    {
        return helper;
    }

    BaseTensorPosHelper *TensorPosHelperParam::helper = nullptr;

    TensorPosHelperPrelude::TensorPosHelperPrelude(BaseTensorPosHelper *helper)
    {
        TensorPosHelperParam::set(helper);
    }

    void TensorPosHelperPrelude::done()
    {
        TensorPosHelperParam::set(nullptr);
    }

    void CoreAttention::allocate_pos_tensor(InitContext *ctx)
    {
        pos = pos_helper->allocate_pos_tensor(ctx);
    }

    void CoreAttention::prepare_pos_tensor(ComputeContext *ctx, const int n_past, const int qlen)
    {
        pos_helper->prepare_pos_tensor(ctx, pos, n_past, qlen);
    }

    void CoreAttention::before_forward(ComputeContext *ctx, const int n_past, const int qlen)
    {
        prepare_pos_tensor(ctx, n_past, qlen);
    }

    KVCacheAttention::KVCacheAttention(InitContext *ctx, int num_attention_heads, int num_kv_heads, int k_hidden_size, int v_hidden_size, int max_length,
                         int cache_length):
        CoreAttention(ctx, num_attention_heads, num_kv_heads, max_length),
        k_hidden_size(k_hidden_size),
        v_hidden_size(v_hidden_size),
        cache_length(BlockParams::DisableCache::is_disabled() ? 0 : cache_length),
        k_cache(nullptr), v_cache(nullptr), raw_k(nullptr), raw_v(nullptr)
    {
        if (cache_length > 0)
        {
            if (BlockParams::DisableCache::is_disabled())
            {
                k_cache = ggml::new_tensor_2d(ctx, ggml::type::GGML_TYPE_F16, 1, 1);
                v_cache = ggml::new_tensor_2d(ctx, ggml::type::GGML_TYPE_F16, 1, 1);
            }
            else
            {
                k_cache = ggml::new_tensor_2d(ctx, ggml::type_fallback(ctx->cache_dtype, k_hidden_size / num_kv_heads), k_hidden_size, cache_length);
                switch (v_shape)
                {
                case VShapeFromCache::Len_HeadSize_Heads_Batch:
                    v_cache = ggml::new_tensor_2d(ctx, ggml::type::GGML_TYPE_F16, cache_length, v_hidden_size);
                    break;
                case VShapeFromCache::HeadSize_Len_Heads_Batch:
                    v_cache = ggml::new_tensor_2d(ctx, ggml::type_fallback(ctx->cache_dtype, v_hidden_size / num_kv_heads), v_hidden_size, cache_length);
                    break;
                default:
                    break;
                }
            }

            ggml::set_name(k_cache, "k_cache");
            ggml::set_name(v_cache, "v_cache");
        }
        else;
    }

    size_t KVCacheAttention::read_cache_data(void *buffer, size_t buffer_size) const
    {
        size_t r = 0;
        uint8_t *p = (uint8_t *)buffer;
        if (k_cache)
        {
            size_t s = ggml::nbytes(k_cache) <= buffer_size ? ggml::nbytes(k_cache) : buffer_size;
            Backend::read_tensor_data(k_cache, p, 0, s);
            r += s;
            buffer_size -= s;
            p += s;
        }
        if (v_cache && (buffer_size > 0))
        {
            size_t s = ggml::nbytes(v_cache) <= buffer_size ? ggml::nbytes(v_cache) : buffer_size;
            Backend::read_tensor_data(v_cache, p, 0, s);
            r += s;
        }
        return r;
    }

    size_t KVCacheAttention::write_cache_data(const void *buffer, size_t buffer_size)
    {
        size_t r = 0;
        const uint8_t *p = (const uint8_t *)buffer;
        if (k_cache)
        {
            size_t s = ggml::nbytes(k_cache) <= buffer_size ? ggml::nbytes(k_cache) : buffer_size;
            Backend::write_tensor_data(k_cache, p, 0, s);
            r += s;
            buffer_size -= s;
            p += s;
        }
        if (v_cache && (buffer_size > 0))
        {
            size_t s = ggml::nbytes(v_cache) <= buffer_size ? ggml::nbytes(v_cache) : buffer_size;
            Backend::write_tensor_data(v_cache, p, 0, s);
            r += s;
        }
        return r;
    }

    void KVCacheAttention::before_forward(ComputeContext *ctx, const int n_past, const int qlen)
    {
        CoreAttention::before_forward(ctx, n_past, qlen);

        // shift cache
        if (shift_pending.shift > 0)
        {
            int remain = shift_pending.total - shift_pending.shift;
            if (remain > 0)
            {
                ggml::tensor * k_cache_remain = ggml::view_1d(ctx, k_cache, remain * k_hidden_size,
                                            ggml::row_size(k_cache) * shift_pending.shift);
                ggml::tensor * k_cache_1d = ggml::view_1d(ctx, k_cache, remain * k_hidden_size,
                                            0);

                ggml::tensor * v_cache_remain = ggml::view_2d(ctx, v_cache, remain, v_hidden_size,
                                            cache_length * ggml::element_size(v_cache),
                                            shift_pending.shift * ggml::element_size(v_cache));
                ggml::tensor * v_cache_2d =     ggml::view_2d(ctx, v_cache, remain, v_hidden_size,
                                            cache_length * ggml::element_size(v_cache),
                                            0);

                ggml::build_forward_expand(ctx, ggml::cpy(ctx, k_cache_remain, k_cache_1d));
                ggml::build_forward_expand(ctx, ggml::cpy(ctx, v_cache_remain, v_cache_2d));
            }
            shift_pending.clear();
        }
    }

    void KVCacheAttention::before_eval(ComputeContext *ctx)
    {
        CoreAttention::before_eval(ctx);
        if (nullptr == rt_kv_pos) return;

        const int qlen = (int)ggml::get_dim(rt_kv_pos, 0);
        const int b    = (int)ggml::get_dim(rt_kv_pos, 1);

        std::vector<int> v_pos;
        v_pos.resize(ggml::nelements(rt_kv_pos));
        for (int i = 0; i < b; i++)
        {
            for (int j = 0; j < qlen; j++)
            {
                v_pos[qlen * i + j] = rt_n_past + j;
            }
        }
        Backend::write_tensor_data(rt_kv_pos, v_pos.data());
    }

    void KVCacheAttention::save_to_cache(ComputeContext *ctx, const int n_past, const int qlen,
        ggml::tensor *k, ggml::tensor *v)
    {
        rt_kv_pos = nullptr;

        // important: storing RoPE-ed version of K in the KV cache!
        if (cache_length < 1)
        {
            raw_k = k;
            raw_v = v;
            return;
        }

        // do a favor for MROPE
        if (ggml::get_dim(pos, 0) != qlen)
        {
            rt_n_past = n_past;
            rt_kv_pos = ggml::new_tensor_2d(ctx, ggml::type::GGML_TYPE_I32, qlen, ggml::get_dim(pos, 1));
            ggml::set_input(rt_kv_pos);
        }

        int batch = ggml::get_dim(v, 2);
        CHATLLM_CHECK((batch <= reserved_batch_size) && ((reserved_batch_size % batch) == 0));
        batch_size = batch;

        if (batch < reserved_batch_size)
        {
            batch = reserved_batch_size;
            k = ggml::repeat(ctx, k, 0, 0, 0, batch);
            v = ggml::repeat(ctx, v, 0, 0, batch);
        }

        const int max_length = cache_length / batch;

        // save v
        // v input: [batch, qlen, hidden_size]
        switch (v_shape)
        {
        case VShapeFromCache::Len_HeadSize_Heads_Batch:
            {
                // expected from v_cache: [batch, heads, head_size, qlen]

                ggml::tensor * Vcur = ggml::transpose(ctx, v);
                ggml::tensor * v_cache_view = ggml::view_3d(ctx, v_cache, qlen, v_hidden_size, batch,
                        ggml::element_size(v_cache) * max_length,
                        ggml::element_size(v_cache) * max_length * v_hidden_size,
                        n_past * ggml::element_size(v_cache));

                ggml::build_forward_expand(ctx, ggml::cpy(ctx, Vcur, v_cache_view));
            }
            break;
        case VShapeFromCache::HeadSize_Len_Heads_Batch:
            {
                const int head_size  = v_hidden_size / num_kv_heads;
                const int64_t cache_row_size = ggml::row_size(ggml::type_of(v_cache), head_size);

                ggml::tensor * cache_view = ggml::view_4d(ctx, v_cache, head_size, max_length, num_kv_heads, batch,
                    cache_row_size,
                    cache_row_size * max_length,
                    cache_row_size * max_length * num_kv_heads,
                    0);

                ggml::tensor * v_view = ggml::reshape(ctx, v, head_size, num_kv_heads, qlen, batch);
                v_view = ggml::permute(ctx, v_view, 0, 2, 1, 3);

                ggml::build_forward_expand(ctx, ggml::set_rows(ctx, cache_view, rt_kv_pos ? rt_kv_pos : pos, v_view));
            }
            break;
        }

        // save k
        {
            const int head_size  = k_hidden_size / num_kv_heads;

            ggml::tensor * k_cache_view = ggml::reshape_3d(ctx, k_cache, head_size * num_kv_heads, max_length, batch);
            auto k_view = ggml::reshape(ctx, k, k_hidden_size, qlen, batch);

            ggml::build_forward_expand(ctx, ggml::set_rows(ctx, k_cache_view, rt_kv_pos ? rt_kv_pos : pos, k_view));
        }
    }

    ggml::tensor *KVCacheAttention::get_k_from_cache(ComputeContext *ctx, const int hidden_size, const int n_past, const int qlen)
    {
        if (cache_length < 1)
        {
            ggml::tensor *r = ggml::permute(ctx, raw_k, 0, 2, 1, 3);
            return r;
        }

        ggml::tensor *key_layer = nullptr;

        const int head_size  = k_hidden_size / num_kv_heads;
        const int64_t cache_row_size = ggml::row_size(ggml::type_of(k_cache), head_size);

        key_layer = ggml::view_4d(ctx, k_cache, head_size, num_kv_heads, n_past + qlen, batch_size,
            cache_row_size,
            cache_row_size * num_kv_heads,
            cache_row_size * num_kv_heads * max_length,
            0);

        key_layer = ggml::permute(ctx, key_layer, 0, 2, 1, 3);

        if (ggml::is_quantized(key_layer))
            key_layer = ggml::cont(ctx, key_layer);
        return key_layer;
    }

    ggml::tensor *KVCacheAttention::get_v_from_cache(ComputeContext *ctx, const int hidden_size, const int n_past, const int qlen)
    {
        const int max_length = cache_length / reserved_batch_size;
        const int head_size  = v_hidden_size / num_kv_heads;

        switch (v_shape)
        {
        case VShapeFromCache::Len_HeadSize_Heads_Batch:
            {
                // expected from v_cache: [batch, heads, head_size, qlen]
                if (cache_length < 1)
                {
                    const int head_size = hidden_size / num_attention_heads;

                    // [qlen, hidden_size] -> [heads, head_size, qlen]
                    ggml::tensor *r = ggml::reshape_3d(ctx, raw_v, head_size, num_kv_heads, qlen);  // -> [qlen, heads, head_size]
                    r = ggml::permute(ctx, r, 1, 2, 0, 3);   // [heads, head_size, qlen]
                    r = ggml::cont(ctx, r);
                    return r;
                }

                ggml::tensor * value_layer = ggml::view_4d(ctx,
                                v_cache,
                                n_past + qlen, head_size, num_kv_heads, batch_size,
                                ggml::element_size(v_cache) * max_length,
                                ggml::element_size(v_cache) * max_length * head_size,
                                ggml::element_size(v_cache) * max_length * v_hidden_size,
                                0); // [batch, heads, head_size, klen]
                return value_layer;
            }
            break;
        case VShapeFromCache::HeadSize_Len_Heads_Batch:
            {
                CHATLLM_CHECK(cache_length > 1);

                const int64_t cache_row_size = ggml::row_size(ggml::type_of(v_cache), head_size);

                ggml::tensor * value_layer = ggml::view_4d(ctx,
                                v_cache,
                                head_size, n_past + qlen, num_kv_heads, batch_size,
                                cache_row_size,
                                cache_row_size * max_length,
                                cache_row_size * max_length * num_kv_heads,
                                0);
                return value_layer;
            }
            break;
        default:
            CHATLLM_CHECK(false);
            return nullptr;
        }
    }

    void BaseAttention::set_prec(ggml::prec prec)
    {
        KVCacheAttention::set_prec(prec);
        q_proj.set_prec(prec);
        k_proj.set_prec(prec);
        v_proj.set_prec(prec);
    }

    ggml::tensor *BaseAttention::forward(ComputeContext *ctx, ggml::tensor *hidden_states, int n_past)
    {
        const int hidden_size = o_proj.in_features();
        const int qlen = (int)hidden_states->ne[1];

        before_forward(ctx, n_past, qlen);

        ggml::tensor *tmpq = q_proj.forward(ctx, hidden_states);
        ggml::tensor *tmpk = k_proj.forward(ctx, hidden_states);
        ggml::tensor *tmpv = v_proj.forward(ctx, hidden_states);

        ggml::tensor *scores = cross_attention(ctx, hidden_size, n_past, qlen, tmpq, tmpk, tmpv);

        ggml::tensor *attn_output = o_proj.forward(ctx, scores);
        return attn_output;
    }

    void BaseAttention::load(const std::string &path, TensorLoader *loader)
    {
        KVCacheAttention::load(path, loader);
        q_proj.load(path + "q_proj.", loader);
        k_proj.load(path + "k_proj.", loader);
        v_proj.load(path + "v_proj.", loader);
        o_proj.load(path + "o_proj.", loader);
    }

    void BaseCachelessAttention::save_to_cache(ComputeContext *ctx, const int n_past, const int qlen, ggml::tensor *k, ggml::tensor *v)
    {
        raw_k = k;
        raw_v = v;
    }

    ggml::tensor *BaseCachelessAttention::get_k_from_cache(ComputeContext *ctx, const int hidden_size, const int n_past, const int qlen)
    {
        // [qlen, heads, head_size] -> [heads, qlen, head_size]
        ggml::tensor *r = ggml::permute(ctx, raw_k, 0, 2, 1, 3);
        return r;
    }

    ggml::tensor *BaseCachelessAttention::get_v_from_cache(ComputeContext *ctx, const int hidden_size, const int n_past, const int qlen)
    {
        const int head_size = hidden_size / num_attention_heads;

        // [qlen, hidden_size] -> [heads, head_size, qlen]
        ggml::tensor *r = ggml::reshape_4d(ctx, raw_v, head_size, num_kv_heads, qlen, ggml::get_dim(raw_v, 2));  // -> [qlen, heads, head_size, batch]
        r = ggml::permute(ctx, r, 1, 2, 0, 3);   // [heads, head_size, qlen]
        r = ggml::cont(ctx, r);
        return r;
    }

    BaseBaseSlidingWindowAttentionPartialCache::BaseBaseSlidingWindowAttentionPartialCache(InitContext *ctx, int sliding_window_len, int extra_len,
        int hidden_size, int num_attention_heads, int num_kv_heads, int max_length, bool qkv_bias, bool o_bias):
        BaseBaseSlidingWindowAttentionPartialCache(ctx, sliding_window_len, extra_len, hidden_size, num_attention_heads, num_kv_heads, hidden_size / num_attention_heads, max_length, qkv_bias, o_bias)
    {}

    BaseBaseSlidingWindowAttentionPartialCache::BaseBaseSlidingWindowAttentionPartialCache(InitContext *ctx, int sliding_window_len, int extra_len,
        int hidden_size, int num_attention_heads, int num_kv_heads, int head_dim, int max_length, bool qkv_bias, bool o_bias):
        BlockParams::FlashAttention("0"),
        BaseAttention(ctx, hidden_size, num_attention_heads, num_kv_heads, head_dim, max_length, qkv_bias, o_bias, sliding_window_len + extra_len),
        sliding_window_len(sliding_window_len), extra_len(extra_len),
        indices(ggml::new_tensor_1d(ctx, GGML_TYPE_I32, 1)), // to ensure number of tensors are the same
        cache_offset(0)
    {
        BlockParams::FlashAttention::pop();
    }

    void BaseBaseSlidingWindowAttentionPartialCache::before_forward(ComputeContext *ctx, const int n_past, const int qlen)
    {
        if (n_past == 0) cache_offset = 0;

        pos_helper->prepare_pos_tensor(ctx, pos, n_past, qlen);

        // shift cache
        if (shift_pending.shift > 0)
        {
            // do nothing
            shift_pending.clear();
        }
    }

    void BaseBaseSlidingWindowAttentionPartialCache::before_eval(ComputeContext *ctx)
    {

    }

    void BaseBaseSlidingWindowAttentionPartialCache::save_to_cache(ComputeContext *ctx, const int n_past, const int qlen, ggml::tensor *k, ggml::tensor *v)
    {
        CHATLLM_CHECK(qlen < sliding_window_len)  << "qlen must be < sliding_window_len";

        {
            const int write_offset = cache_offset + n_past;
            const int empty = cache_length - write_offset;

            if (empty < qlen)
            {
                int remain = sliding_window_len - qlen;
                int shift = write_offset <= cache_length ? write_offset - remain : cache_length - remain;
                CHATLLM_CHECK(shift >= 0);
                if (cache_offset - shift + n_past < 0)
                    shift = cache_offset + n_past;

                ggml::tensor * k_cache_remain = ggml::view_1d(ctx, k_cache, remain * k_hidden_size,
                                            ggml::row_size(k_cache) * shift);
                ggml::tensor * k_cache_1d = ggml::view_1d(ctx, k_cache, remain * k_hidden_size,
                                            0);

                ggml::tensor * k_remain_dup = ggml::dup(ctx, k_cache_remain);

                ggml::tensor * v_cache_remain = ggml::view_2d(ctx, v_cache, remain, v_hidden_size,
                                            cache_length * ggml::element_size(v_cache),
                                            shift * ggml::element_size(v_cache));
                ggml::tensor * v_cache_2d =     ggml::view_2d(ctx, v_cache, remain, v_hidden_size,
                                            cache_length * ggml::element_size(v_cache),
                                            0);

                ggml::tensor * v_remain_dup = ggml::dup(ctx, v_cache_remain);

                ggml::build_forward_expand(ctx, ggml::cpy(ctx, k_remain_dup, k_cache_1d));
                ggml::build_forward_expand(ctx, ggml::cpy(ctx, v_remain_dup, v_cache_2d));

                cache_offset -= shift;
            }
        }

        // patch n_past for memory estimation
        const int write_offset = cache_offset + n_past < cache_length ? cache_offset + n_past : cache_length - qlen;
        if (cache_offset + n_past >= cache_length) cache_offset = 0;

        // compute the transposed [N, n_embd] V matrix
        ggml::tensor * Vcur = ggml::transpose(ctx, v); // ggml::reshape_2d(ctx, tmpv, kv_hidden_size, qlen));

        ggml::tensor * k_cache_view = ggml::view_1d(ctx, k_cache, qlen * k_hidden_size,
                                    ggml::row_size(k_cache) * write_offset);

        ggml::tensor * v_cache_view = ggml::view_2d(ctx, v_cache, qlen, v_hidden_size,
                cache_length * ggml::element_size(v_cache), write_offset * ggml::element_size(v_cache));

        ggml::tensor * k_view = ggml::view_1d(ctx, k, qlen * k_hidden_size, 0);

        // important: storing RoPE-ed version of K in the KV cache!
        ggml::build_forward_expand(ctx, ggml::cpy(ctx, k_view, k_cache_view));
        ggml::build_forward_expand(ctx, ggml::cpy(ctx, Vcur, v_cache_view));
    }

    ggml::tensor *BaseBaseSlidingWindowAttentionPartialCache::get_k_from_cache(ComputeContext *ctx, const int hidden_size, const int n_past, const int qlen)
    {
        const int head_size = hidden_size / num_attention_heads;
        int64_t len = n_past + qlen;
        if (len > sliding_window_len)
            len = sliding_window_len;
        int64_t offset = cache_offset + n_past + qlen - len;

        // patch memory estimation
        if (offset + len > cache_length)
            offset = 0;

        CHATLLM_CHECK(offset >= 0) << "offset must >= 0";

        ggml::tensor *key_layer = nullptr;

        key_layer = ggml::view_1d(ctx, k_cache, len * k_hidden_size, offset * ggml::row_size(k_cache));
        key_layer = ggml::reshape_3d(ctx, key_layer, head_size, num_kv_heads, len);  // [qlen, heads, head_size]
        key_layer = ggml::permute(ctx, key_layer, 0, 2, 1, 3);                       // [heads, qlen, head_size]
        if (ggml::is_quantized(key_layer))
            key_layer = ggml::cont(ctx, key_layer);

        return key_layer;
    }

    ggml::tensor *BaseBaseSlidingWindowAttentionPartialCache::get_v_from_cache(ComputeContext *ctx, const int hidden_size, const int n_past, const int qlen)
    {
        const int head_size = hidden_size / num_attention_heads;
        int64_t len = n_past + qlen;
        if (len > sliding_window_len)
            len = sliding_window_len;
        int64_t offset = cache_offset + n_past + qlen - len;

        // patch for memory estimation
        if (offset + len > cache_length)
            offset = 0;

        if (offset == 1)
            offset = 1;

        ggml::tensor * value_layer = ggml::view_3d(ctx,
                        v_cache,
                        len, head_size, num_kv_heads,
                        cache_length * ggml::element_size(v_cache),
                        cache_length * ggml::element_size(v_cache) * head_size,
                        offset * ggml::element_size(v_cache)); // [heads, head_size, klen]

        // TODO: optimization: re-org the shape of v_cache? or waiting for ggml to support misaligned mul_mat.
        const int align = ctx->get_backend()->is_cpu() ? 1 : (int)ctx->get_allocator()->get_alignment(BackendBufAllocator::Usage::Matrix);
        if ((offset * ggml::element_size(v_cache)) % align != 0)
        {
            value_layer = ggml::cont(ctx, value_layer);
        }
        return value_layer;
    }


    ALiBiSelfAttention::ALiBiSelfAttention(InitContext *ctx, int hidden_size, int num_attention_heads, int num_kv_heads, int max_length)
        : BaseAttention(ctx, hidden_size, num_attention_heads, num_kv_heads, max_length, false, false)
    {
        bias_max = 8.0f;
        scale = 1.0f / sqrtf(float(hidden_size / num_attention_heads));
        mask = ggml::new_tensor_2d(ctx, GGML_TYPE_F32, max_length, max_length);

        std::vector<float> v_mask;
        v_mask.resize(max_length * max_length);
        float *data = v_mask.data();

        for (int i = 0; i < max_length; i++)
        {
            for (int j = 0; j < max_length; j++)
            {
                int pos = i * max_length + j;
                if (j > i)
                    data[pos] = -INFINITY;
                else
                    data[pos] = -(float)std::abs(j - i);
            }
        }

        ctx->get_allocator()->alloc(mask);
        Backend::write_tensor_data(mask, data);
    }

    ggml::tensor *ALiBiSelfAttention::attn_scores_to_probs(ComputeContext *ctx, int hidden_size, const int n_past, const int qlen,
        ggml::tensor *attn_scores)
    {
        ggml::tensor *sub_mask = ggml::view_2d(ctx, mask, n_past + qlen, qlen, max_length * ggml::element_size(mask), n_past * max_length * ggml::element_size(mask));
        sub_mask = ggml::cont(ctx, sub_mask);

        ggml::tensor *attn_probs = ggml::soft_max_ext(ctx, attn_scores, sub_mask, scale, bias_max);

        return attn_probs;
    }

    QWenSelfAttention::QWenSelfAttention(InitContext *ctx, int hidden_size, int num_attention_heads, int max_length)
        : RoPESelfAttention(ctx, hidden_size, num_attention_heads, max_length, true, false),
            seq_length(0),
            use_dynamic_ntk(false),
            use_logn_attn(false),
            logn_list(ggml::new_tensor_1d(ctx, GGML_TYPE_F32, max_length))
    {
        ctx->get_allocator()->alloc(logn_list);
        logn_list_data.resize(max_length);
    }

    void QWenSelfAttention::config(int rope_dim, float rope_freq_base, int seq_length, bool use_dynamic_ntk, bool use_logn_attn)
    {
        this->rope_dim = rope_dim;
        this->freq_base = rope_freq_base;
        this->seq_length = seq_length;
        this->use_dynamic_ntk = use_dynamic_ntk;
        this->use_logn_attn = use_logn_attn;

        if (use_logn_attn)
        {
            float *p = (float *)logn_list_data.data();
            for (int i = 0; i < max_length; i++)
                p[i] = i > seq_length ? logf(float(i)) / logf((float)seq_length) : 1.0f;
            Backend::write_tensor_data(logn_list, logn_list_data.data());
        }
    }

    ggml::tensor *QWenSelfAttention::apply_pos_embedding_k(ComputeContext *ctx, ggml::tensor *k, int hidden_size, int qlen, ggml::tensor * past) const
    {
        // [qlen, heads, head_size]
        return ggml::map_custom2(ctx, k, past, ggml_compute_forward_ntk_dynamic_rope, GGML_N_TASKS_MAX, const_cast<QWenSelfAttention *>(this));
    }

    ggml::tensor *QWenSelfAttention::apply_pos_embedding_q(ComputeContext *ctx, ggml::tensor *q, int hidden_size, int qlen, ggml::tensor * past) const
    {
        // [qlen, heads, head_size];
        ggml::tensor *r = ggml::map_custom2(ctx, q, past, ggml_compute_forward_ntk_dynamic_rope, GGML_N_TASKS_MAX, const_cast<QWenSelfAttention *>(this));
        if (use_logn_attn)
        {
            const int *p = (const int *)past->data;
            int last_n = p[qlen - 1];
            if (last_n > seq_length)
            {
                ggml::tensor *scale = ggml::view_1d(ctx, logn_list, qlen, p[0] * ggml::element_size(logn_list));
                r = ggml::map_custom2(ctx, r, scale, ggml_compute_forward_mat_scale, GGML_N_TASKS_MAX, nullptr);
            }
        }
        return r;
    }

    void BlueLMSelfAttention::config(float rope_theta, float rope_scaling_factor, float rope_scaling_power)
    {
        this->freq_base = rope_theta;
        this->rope_scaling_factor = rope_scaling_factor;
        this->rope_scaling_power = rope_scaling_power;
    }

    void BlueLMSelfAttention::build_inv_freq_if_needed(int hidden_size)
    {
        if (cached_hidden_size != hidden_size)
        {
            cached_hidden_size = hidden_size;
            build_ntk_mixed_inv_freq(rope_dim, inv_freq, (int)((float)max_length / rope_scaling_factor), freq_base, rope_scaling_factor, rope_scaling_power);
        }
    }

    ggml::tensor *BlueLMSelfAttention::apply_pos_embedding_k(ComputeContext *ctx, ggml::tensor *k, int hidden_size, int qlen, ggml::tensor * past) const
    {
        const_cast<BlueLMSelfAttention *>(this)->rope_dim = hidden_size / num_attention_heads;
        if (rope_scaling_power > 0.0)
        {
            const_cast<BlueLMSelfAttention *>(this)->build_inv_freq_if_needed(hidden_size);
            return ggml::map_custom2(ctx, k, past, ggml_compute_forward_ntk_mix_rope, GGML_N_TASKS_MAX, const_cast<BlueLMSelfAttention *>(this));
        }
        else
            return RoPESelfAttention::apply_pos_embedding_k(ctx, k, hidden_size, qlen, past);
    }

    ggml::tensor *BlueLMSelfAttention::apply_pos_embedding_q(ComputeContext *ctx, ggml::tensor *q, int hidden_size, int qlen, ggml::tensor * past) const
    {
        const_cast<BlueLMSelfAttention *>(this)->rope_dim = hidden_size / num_attention_heads;
        if (rope_scaling_power > 0.0)
        {
            const_cast<BlueLMSelfAttention *>(this)->build_inv_freq_if_needed(hidden_size);
            return ggml::map_custom2(ctx, q, past, ggml_compute_forward_ntk_mix_rope, GGML_N_TASKS_MAX, const_cast<BlueLMSelfAttention *>(this));
        }
        else
            return RoPESelfAttention::apply_pos_embedding_q(ctx, q, hidden_size, qlen, past);
    }

    ggml::tensor *RobertaBlock::forward(ComputeContext *ctx, ggml::tensor *hidden_states, int n_past)
    {
        // CAUTION: MEMORY REUSED BETWEEN LAYERS

        ggml::tensor *attn_outputs = attention.forward(ctx, hidden_states, n_past);

        // see XLMRobertaSelfOutput
        ggml::tensor *sum = ggml::add(ctx, hidden_states, attn_outputs);
        ggml::tensor *attention_output = post_attention_layernorm.forward(ctx, sum);

        ggml::tensor *r = mlp.forward(ctx, attention_output);
        return r;
    }

    void RobertaBlock::load(const std::string &path, TensorLoader *loader)
    {
        Block::load(path, loader);
        attention.load(path + "attention.self.", loader);
        post_attention_layernorm.load(path + "post_attention_layernorm.", loader);
        mlp.load(path + "mlp.", loader);
        output_layernorm.load(path + "output_layernorm.", loader);
    }

    ggml::tensor *RobertaOutput::forward(ComputeContext *ctx, ggml::tensor *hidden_states, ggml::tensor *attention_output)
    {
        ggml::tensor *r = dense.forward(ctx, hidden_states);
        r = ggml::add_inplace(ctx, r, attention_output);
        r = norm.forward(ctx, r);
        return r;
    }

    void RobertaOutput::load(const std::string &path, TensorLoader *loader)
    {
        Block::load(path, loader);
        dense.load(path + "dense.", loader);
        norm.load(path + "ln.", loader);
    }

    ggml::tensor *RobertaMLP::forward(ComputeContext *ctx, ggml::tensor *hidden_states)
    {
        ggml::tensor *temp = intermediate.forward(ctx, hidden_states);
        temp = ggml::act(ctx, act, temp);
        temp = output.forward(ctx, temp, hidden_states);
        return temp;
    }

    void RobertaMLP::load(const std::string &path, TensorLoader *loader)
    {
        Block::load(path, loader);
        intermediate.load(path + "intermediate.dense.", loader);
        output.load(path + "output.", loader);
    }

    void Phi3SUSelfAttention::config(InitContext *ctx, int original_max_position_embeddings, float rope_theta, float short_scaling_factor, float long_scaling_factor, int factor_len, const float *short_factor, const float *long_factor)
    {
        if (freq_factors == nullptr)
        {
            rope_dim = factor_len * 2;
            freq_factors = ggml::new_tensor_1d(ctx, GGML_TYPE_F32, factor_len);
            ctx->get_allocator()->alloc(freq_factors);
        }

        const float *factors = nullptr;
        this->freq_base = rope_theta;
        if (max_length > original_max_position_embeddings)
        {
            attn_factor = long_scaling_factor;
            factors = long_factor;
        }
        else
        {
            attn_factor = short_scaling_factor;
            factors = short_factor;
        }

        CHATLLM_CHECK(rope_dim == factor_len * 2) << "factor_len mismatch!";

        Backend::write_tensor_data(freq_factors, factors);
    }

    BaseCombinedMLP::BaseCombinedMLP(InitContext *ctx, Block *mlp1, Block *mlp2)
        :  mlp1(mlp1), mlp2(mlp2)
    {}

    ggml::tensor *BaseCombinedMLP::forward(ComputeContext *ctx, ggml::tensor *hidden_states)
    {
        rt_mlp1_output = mlp1->forward(ctx, hidden_states);
        rt_mlp2_output = mlp2->forward(ctx, hidden_states);
        ggml::tensor *r = ggml::add(ctx, rt_mlp1_output, rt_mlp2_output);
        return r;
    }

    ggml::tensor *BaseCombinedMLP::forward(ComputeContext *ctx, ggml::tensor *hidden_states, ggml::tensor *hidden_states2)
    {
        rt_mlp1_output = mlp1->forward(ctx, hidden_states, hidden_states2);
        rt_mlp2_output = mlp2->forward(ctx, hidden_states);
        ggml::tensor *r = ggml::add(ctx, rt_mlp1_output, rt_mlp2_output);
        return r;
    }

    int64_t BaseCombinedMLP::get_param_num(bool effective_only) const
    {
        int64_t r = 0;
        r += mlp1->get_param_num(effective_only);
        r += mlp2->get_param_num(effective_only);
        return r;
    }

    void BaseCombinedMLP::set_id(int id)
    {
        Block::set_id(id);
        mlp1->set_id(id);
        mlp2->set_id(id);
    }

    void BaseCombinedMLP::load(const std::string &path, TensorLoader *loader)
    {
        Block::load(path, loader);
        mlp1->load(path + "mlp1.", loader);
        mlp2->load(path + "mlp2.", loader);
    }

    MultiMLP::MultiMLP(InitContext *ctx, int hidden_size, int intermediate_size, int num_local_experts, int num_experts_per_tok,
                ActFunc act, bool use_bias, int group_size)
        :
        gate(ctx, hidden_size, intermediate_size, num_local_experts, use_bias),
        down(ctx, intermediate_size, hidden_size, num_local_experts, use_bias),
        up  (ctx, hidden_size, intermediate_size, num_local_experts, use_bias),
        act(act), num_local_experts(num_local_experts), num_experts_per_tok(num_experts_per_tok), group_size(group_size)
    {
    }

    ggml::tensor *MultiMLP::forward(ComputeContext *ctx, ggml::tensor *hidden_states,
        ggml::tensor *selected_experts)
    {
        if (group_size > 1)
            selected_experts = ggml::int_div(ctx, selected_experts, group_size);

        ggml::tensor *gated = gate.forward(ctx, hidden_states, selected_experts); // [n_ff, num_experts_per_tok, qlen]
        ggml::tensor *act = ggml::act(ctx, this->act, gated);
        ggml::tensor *upped = up.forward(ctx, hidden_states, selected_experts); // [n_ff, num_experts_per_tok, qlen]

        ggml::tensor *par = ggml::mul_inplace(ctx, upped, act); // [n_ff, num_experts_per_tok, qlen]

        ggml::tensor * experts = down.forward(ctx, par, selected_experts); // [hidden_size, num_experts_per_tok, qlen]
        return experts;
    }

    int64_t MultiMLP::get_param_num(bool effective_only) const
    {
        int64_t r = 0;
        r += gate.get_param_num(effective_only);
        r += down.get_param_num(effective_only);
        r += up.get_param_num(effective_only);
        if (effective_only)
        {
            r /= num_local_experts;
            r *= num_experts_per_tok;
        }
        return r;
    }

    void MultiMLP::load(const std::string &path, TensorLoader *loader)
    {
        loader->read_tensor(path + "experts_down.weight", path, num_local_experts, ".down_proj.weight", down.weight);
        loader->read_tensor(path + "experts_gate.weight", path, num_local_experts, ".gate_proj.weight", gate.weight);
        loader->read_tensor(path + "experts_up.weight",   path, num_local_experts, ".up_proj.weight",   up.weight);
        if (down.bias)
        {
            loader->read_tensor(path + "experts_down.bias", path, num_local_experts, ".down_proj.bias", down.bias);
            loader->read_tensor(path + "experts_gate.bias", path, num_local_experts, ".gate_proj.bias", gate.bias);
            loader->read_tensor(path + "experts_up.bias",   path, num_local_experts, ".up_proj.bias",   up.bias);
        }
    }

    GenericSparseMLP::GenericSparseMLP(InitContext *ctx, int hidden_size, int num_local_experts, int num_experts_per_tok,
                  bool gate_score_use_bias, bool grouped_max, bool router_scale, bool gate_use_bias)
        :
            num_local_experts(num_local_experts), num_experts_per_tok(num_experts_per_tok),
            gate(ctx, hidden_size, num_local_experts, gate_use_bias),
            mover(new CPUMover(ctx, ctx->user_options.moe_on_cpu)),
            gate_score_correction_bias(gate_score_use_bias ? ggml::new_tensor_1d(ctx, GGML_TYPE_F32, num_local_experts) : nullptr),
            group_indices(grouped_max ? ggml::new_tensor_2d(ctx, GGML_TYPE_I32, 1, num_experts_per_tok) : nullptr),
            router_scale(router_scale ? ggml::new_tensor_1d(ctx, GGML_TYPE_F32, num_local_experts) : nullptr),
            norm_topk_prob(true),
            score_func(ScoreFunc::Softmax),
            routed_scaling_factor(-1.0f),
            always_scaling(false),
            pre_weighting(false),
            p_experts(nullptr)
    {
        delete mover;
        mover = nullptr;

        if (group_indices)
        {
            ctx->get_allocator()->alloc(group_indices);
            std::vector<int> data;
            data.resize(num_experts_per_tok);
            int group_size = num_local_experts / num_experts_per_tok;
            for (int i = 0; i < num_experts_per_tok; i++)
            {
                data[i] = i * group_size;
            }
            Backend::write_tensor_data(group_indices, data.data());
        }
    }

    ggml::tensor *GenericSparseMLP::forward(ComputeContext *ctx, ggml::tensor *hidden_states)
    {
        return forward(ctx, hidden_states, hidden_states);
    }

    ggml::tensor *GenericSparseMLP::forward(ComputeContext *ctx, ggml::tensor *hidden_states, ggml::tensor *hidden_states_for_gating)
    {
        const int64_t qlen        = hidden_states->ne[1];
        const int n_expert = num_local_experts;

        ggml::tensor * logits = gate.forward(ctx, hidden_states_for_gating ? hidden_states_for_gating : hidden_states); // [qlen, num_experts]

        CPUMover mover(ctx, ctx->user_options.moe_on_cpu);

        ggml::tensor * probs = nullptr;
        switch (score_func)
        {
        case ScoreFunc::Softmax:
            probs = ggml::soft_max(ctx, logits); // [qlen, num_experts]
            break;
        case ScoreFunc::Sigmoid:
            probs = ggml::sigmoid(ctx, logits);  // [qlen, num_experts]
            break;
        default:
            CHATLLM_CHECK(false) << "Invalid score_func!";
            break;
        }

        ggml::tensor * corrected_score = probs;
        if (gate_score_correction_bias)
        {
            corrected_score = ggml::add(ctx, corrected_score, gate_score_correction_bias);
        }

        // select experts
        ggml::tensor * selected_experts = select_experts(ctx, corrected_score);

        if (router_scale)
        {
            probs = ggml::mul(ctx, probs, router_scale);
        }

        ggml::tensor * weights = ggml::get_rows(ctx,
            ggml::reshape_3d(ctx, probs, 1, n_expert, qlen), selected_experts); // [1, num_experts_per_tok, qlen]

        if (norm_topk_prob) {
            weights = ggml::reshape_2d(ctx, weights, num_experts_per_tok, qlen);

            ggml::tensor * weights_sum = ggml::sum_rows(ctx, weights); // [1, n_tokens]

            weights = ggml::div(ctx, weights, weights_sum); // [num_experts_per_tok, n_tokens]
            weights = ggml::reshape_3d(ctx, weights, 1, num_experts_per_tok, qlen);

            if (always_scaling && (routed_scaling_factor > 0))
            {
                weights = ggml::scale(ctx, weights, routed_scaling_factor);
            }
        }
        else
        {
            if (routed_scaling_factor > 0.0f)
                weights = ggml::scale(ctx, weights, routed_scaling_factor);
        }

        return forward_with_experts(ctx, hidden_states, selected_experts, weights);
    }

    ggml::tensor *GenericSparseMLP::select_experts(ComputeContext *ctx, ggml::tensor *corrected_score)
    {
        const int n_expert = num_local_experts;
        ggml::tensor * selected_experts = nullptr;
        if (group_indices)
        {
            const int experts_per_group = n_expert / num_experts_per_tok;
            ggml::tensor *grouped_scores = ggml::reshape_4d(ctx, corrected_score, experts_per_group, num_experts_per_tok,
                                                            ggml::get_dim(corrected_score, 1), ggml::get_dim(corrected_score, 2));
            selected_experts = ggml::top_k(ctx, grouped_scores, 1);

            selected_experts = ggml::map_custom1(ctx, selected_experts, ggml_custom_group_index_boost, GGML_N_TASKS_MAX, (void *)(intptr_t)experts_per_group);

            selected_experts = ggml::reshape_3d(ctx, selected_experts, ggml::get_dim(selected_experts, 0) * ggml::get_dim(selected_experts, 1),
                ggml::get_dim(corrected_score, 1), ggml::get_dim(corrected_score, 2));
        }
        else
        {
            selected_experts = ggml::top_k(ctx, corrected_score, num_experts_per_tok); // [qlen, num_experts_per_tok]
        }

        return selected_experts;
    }

    // selected_experts: [qlen, num_experts_per_tok]
    // weights:          [1, num_experts_per_tok, qlen]
    ggml::tensor *GenericSparseMLP::forward_with_experts(ComputeContext *ctx, ggml::tensor *hidden_states,
            ggml::tensor *selected_experts,
            ggml::tensor *weights,
            std::function<ggml::tensor *(ComputeContext *ctx, ggml::tensor *hidden_states,
                ggml::tensor *selected_experts)> experts_forward)
    {
        const int64_t hidden_size = hidden_states->ne[0];
        const int64_t qlen        = hidden_states->ne[1];

        hidden_states = ggml::reshape_3d(ctx, hidden_states, hidden_size, 1, qlen);
        if (pre_weighting)
        {
            hidden_states = ggml::mul(ctx, hidden_states, weights);
        }

        ggml::tensor * experts = experts_forward(ctx, hidden_states, selected_experts);

        if (!pre_weighting)
        {
            experts = ggml::mul(ctx, experts, weights);
        }

        ggml::tensor * moe_out = nullptr;
        for (int i = 0; i < num_experts_per_tok; ++i)
        {
            ggml::tensor * cur_expert = ggml::view_2d(ctx, experts, hidden_size, qlen,
                                                    experts->nb[2], i * experts->nb[1]);

            moe_out = i == 0 ? cur_expert : ggml::add(ctx, moe_out, cur_expert);
        }

        if (num_experts_per_tok == 1) {
            // avoid returning a non-contiguous tensor
            moe_out = ggml::cont(ctx, moe_out);
        }

        return moe_out;
    }

    ggml::tensor *GenericSparseMLP::forward_with_experts(ComputeContext *ctx, ggml::tensor *hidden_states,
            ggml::tensor *selected_experts,
            ggml::tensor *weights)
    {
        return forward_with_experts(ctx, hidden_states, selected_experts, weights,
            [this](ComputeContext *ctx, ggml::tensor *hidden_states, ggml::tensor *selected_experts)
            {
                return calc_experts_outputs(ctx, hidden_states, selected_experts);
            });
    }

    ggml::tensor *GenericSparseMLP::calc_experts_outputs(ComputeContext *ctx, ggml::tensor *hidden_states,
            ggml::tensor *selected_experts)
    {
        return p_experts->forward(ctx, hidden_states, selected_experts);
    }

    int64_t GenericSparseMLP::get_param_num(bool effective_only) const
    {
        int64_t r = 0;
        r += gate.get_param_num(effective_only);
        r += ggml::nelements(gate_score_correction_bias);
        r += ggml::nelements(router_scale);

        return r;
    }

    void GenericSparseMLP::load(const std::string &path, TensorLoader *loader)
    {
        Block::load(path, loader);
        gate.load(path + "gate.", loader);

        if (gate_score_correction_bias)
        {
            loader->read_tensor(path + "gate_score_correction_bias", gate_score_correction_bias);
        }
        if (router_scale)
        {
            loader->read_tensor(path + "router_scale", router_scale);
        }
    }

    void GenericSparseMLP::set_experts(MultiMLP *experts)
    {
        p_experts = experts;
    }

    ggml::tensor *GenericGroupedSparseMoE::select_experts(ComputeContext *ctx, ggml::tensor *corrected_score)
    {
        const int n_expert = num_local_experts;
        const int experts_per_group = n_expert / n_group;

        if (experts_per_group == 1)
        {
            return GenericSparseMLP::select_experts(ctx, corrected_score);
        }

        CHATLLM_CHECK(ggml::get_dim(corrected_score, 2) == 1);

        ggml::tensor * selected_experts = nullptr;

        ggml::tensor *grouped_scores = ggml::reshape_4d(ctx, corrected_score, experts_per_group, n_group,
                                                        ggml::get_dim(corrected_score, 1), ggml::get_dim(corrected_score, 2));
        selected_experts = ggml::top_k(ctx, grouped_scores, topk_group);

        ggml::tensor *selected_experts_i64 = ggml::cast_int_to_i64(ctx, selected_experts);

        CHATLLM_CHECK(ggml::get_dim(grouped_scores, 3) == 1);
        grouped_scores                      = ggml::reshape_4d(ctx, grouped_scores, 1, ggml::get_dim(grouped_scores, 0), ggml::get_dim(grouped_scores, 1), ggml::get_dim(grouped_scores, 2));
        ggml::tensor *selected_group_scores = ggml::scale(ctx, grouped_scores, 0.0f);
        grouped_scores        = ggml::get_rows(ctx, grouped_scores, selected_experts);
        selected_group_scores = ggml::set_rows(ctx, selected_group_scores, selected_experts_i64, grouped_scores);

        selected_group_scores = ggml::reshape_3d(ctx, selected_group_scores,
            ggml::get_dim(corrected_score, 0), ggml::get_dim(corrected_score, 1), ggml::get_dim(corrected_score, 2));

        selected_experts = ggml::top_k(ctx, selected_group_scores, num_experts_per_tok);

        return selected_experts;
    }
}
