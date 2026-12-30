// In a oneAPI 2026.2 shell, set out to the output directory of scripts/build_onednn_313_sycl.sh.
// icpx -std=c++17 -O2 -fsycl -I"$out/optimized/include" benchmarks/bench_a7x0_onednn.cpp -L"$out/optimized/lib" -ldnnl -o "$out/a750-check"
// LD_LIBRARY_PATH="$out/reference/lib:$LD_LIBRARY_PATH" "$out/a750-check" 4096
// LD_LIBRARY_PATH="$out/optimized/lib:$LD_LIBRARY_PATH" "$out/a750-check" 4096
//
// Timings are warm medians over seven rounds. setup_ns covers descriptors, memory and primitive
// creation. full_ns includes setup, execution and one wait per batch. Use --cpu with the full build profile.

#include <oneapi/dnnl/dnnl_sycl.hpp>
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <future>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using memory = dnnl::memory;
using dt = memory::data_type;
using dims = memory::dims;
using engine = dnnl::engine;
using matmul = dnnl::matmul;
using clock_type = std::chrono::steady_clock;
using bf16 = sycl::ext::oneapi::bfloat16;

static void require(bool ok, const std::string &msg) {
    if (!ok) throw std::runtime_error(msg);
}

struct allocation {
    sycl::context ctx;
    void *ptr;
    allocation(sycl::queue &q, size_t n, sycl::usm::alloc type = sycl::usm::alloc::device)
        : ctx(q.get_context()), ptr(n ? sycl::malloc(n, q, type) : nullptr) {
        require(!n || ptr, "USM allocation failed");
    }
    ~allocation() {
        if (ptr) sycl::free(ptr, ctx);
    }
    allocation(const allocation &) = delete;
    allocation &operator=(const allocation &) = delete;
};

static void memory_tests(const engine &eng, sycl::queue &q) {
    const memory::desc md({16}, dt::u8, {1});
    auto probe = [&](const char *tag, void *p, bool must_succeed) {
        dnnl_memory_t m1 = nullptr, m2 = nullptr;
        auto s1 =
            dnnl_sycl_interop_memory_create(&m1, md.get(), eng.get(), dnnl_sycl_interop_usm, p);
        auto s2 = dnnl_sycl_interop_memory_create_v2(&m2, md.get(), eng.get(),
                                                     dnnl_sycl_interop_usm, 1, &p);
        require(s1 == s2 && (!must_succeed || s1 == dnnl_success), tag);
        for (auto m : {m1, m2}) {
            if (s1 != dnnl_success) {
                require(s1 == dnnl_invalid_arguments && m == nullptr, tag);
                continue;
            }
            memory wrapped(m);
            auto handle = wrapped.get_data_handle();
            if (p == DNNL_MEMORY_ALLOCATE)
                require(handle != nullptr, tag);
            else
                require(handle == p, tag);
        }
        std::cout << "handle=" << tag << " status=" << int(s1) << '\n';
    };
    probe("none", nullptr, true);
    probe("allocate", DNNL_MEMORY_ALLOCATE, true);
    const auto device = q.get_device();
    uint8_t plain[16] = {};
    probe("ordinary", plain, false);
    for (const auto kind :
         {sycl::usm::alloc::device, sycl::usm::alloc::shared, sycl::usm::alloc::host}) {
        if (kind == sycl::usm::alloc::device && !device.has(sycl::aspect::usm_device_allocations))
            continue;
        if (kind == sycl::usm::alloc::shared && !device.has(sycl::aspect::usm_shared_allocations))
            continue;
        if (kind == sycl::usm::alloc::host && !device.has(sycl::aspect::usm_host_allocations))
            continue;
        allocation usm(q, 64, kind);
        auto p = static_cast<uint8_t *>(usm.ptr);
        probe(kind == sycl::usm::alloc::device
                  ? "device"
                  : (kind == sycl::usm::alloc::shared ? "shared" : "host"),
              p, true);
        probe("subpointer", p + 16, true);
        if (eng.get_kind() == engine::kind::gpu)
            q.memset(p, 37, 64).wait_and_throw();
        else if (kind != sycl::usm::alloc::device)
            std::memset(p, 37, 64);
        memory m(md, eng, p);
        m.set_data_handle(p + 16);
        require(m.get_data_handle() == p + 16, "changed handle");
        if (eng.get_kind() == engine::kind::gpu || kind != sycl::usm::alloc::device) {
            auto *mapped = m.map_data<uint8_t>();
            require(mapped && mapped[0] == 37 && mapped[15] == 37, "map");
            mapped[3] = 51;
            m.unmap_data(mapped);
            uint8_t received = 0;
            if (eng.get_kind() == engine::kind::gpu)
                q.memcpy(&received, p + 19, 1).wait_and_throw();
            else
                received = p[19];
            require(received == 51, "unmap");
        }
        m.set_data_handle(nullptr);
        require(!m.get_data_handle(), "cleared handle");
    }
    sycl::context other(device);
    sycl::queue other_queue(other, device, sycl::property::queue::in_order{});
    allocation foreign(other_queue, 64);
    probe("other_context", foreign.ptr, false);
    dnnl_memory_t invalid = nullptr;
    require(dnnl_sycl_interop_memory_create_v2(&invalid, md.get(), eng.get(), dnnl_sycl_interop_usm,
                                               0, &foreign.ptr) == dnnl_invalid_arguments,
            "zero handles");
    require(dnnl_sycl_interop_memory_create_v2(&invalid, md.get(), eng.get(), dnnl_sycl_interop_usm,
                                               1, nullptr) == dnnl_invalid_arguments,
            "null handles");
    sycl::buffer<uint8_t, 1> buffer(sycl::range<1>(16));
    const auto buf = dnnl::sycl_interop::make_memory(md, eng, buffer);
    require(dnnl::sycl_interop::get_memory_kind(buf) == dnnl::sycl_interop::memory_kind::buffer,
            "buffer");
}

template <class F> static double median_ns(int count, F fn) {
    std::vector<double> samples;
    for (int r = 0; r < 7; ++r) {
        const auto start = clock_type::now();
        fn(count);
        const auto elapsed = std::chrono::duration<double, std::nano>(clock_type::now() - start);
        samples.push_back(elapsed.count() / count);
    }
    std::sort(samples.begin(), samples.end());
    return samples[3];
}

struct shape {
    int m, k, n;
};
template <typename T>
static std::string exercise(const engine &eng, sycl::queue &q, shape dims_in, dt type, int seed,
                            int iterations, bool time) {
    const int m = dims_in.m, k = dims_in.k, n = dims_in.n;
    const bool cpu = eng.get_kind() == engine::kind::cpu;
    auto stream = dnnl::sycl_interop::make_stream(eng, q);
    const auto kind = cpu ? sycl::usm::alloc::shared : sycl::usm::alloc::device;
    const auto ad = [&] { return memory::desc({1, 1, m, k}, type, {m * k, m * k, k, 1}); };
    const auto bd = [&] { return memory::desc({1, 1, k, n}, type, {n * k, n * k, 1, k}); };
    const auto cd = [&] { return memory::desc({1, 1, m, n}, dt::f32, {m * n, m * n, 1, m}); };
    const auto attr = [&] {
        dnnl::primitive_attr a;
        a.set_scratchpad_mode(dnnl::scratchpad_mode::user);
        if (!cpu) a.set_fpmath_mode(dnnl::fpmath_mode::f16);
        return a;
    };
    const auto ma = ad(), mb = bd(), mc = cd();
    auto pd = matmul::primitive_desc(eng, ma, mb, mc, attr());
    const auto sp_bytes = pd.scratchpad_desc().get_size();
    allocation a(q, ma.get_size(), kind), b(q, mb.get_size(), kind);
    allocation c(q, mc.get_size() + 16, kind), scratch(q, sp_bytes, kind);

    std::vector<T> aa(m * k, T(0.0f)), bb(k * n, T(0.0f));
    const auto av = [=](int i, int p) { return (i * 13 + p * 5 + 3 * seed) % 7 - 3; };
    const auto bv = [=](int j, int p) { return (j * 7 + p * 13 + seed) % 5 - 2; };
    for (int i = 0; i < m; ++i)
        for (int p = (i + seed) % 64; p < k; p += 64) aa[i * k + p] = T(float(av(i, p)));
    for (int j = 0; j < n; ++j)
        for (int p = 0; p < k; ++p) bb[j * k + p] = T(float(bv(j, p)));
    if (cpu) {
        std::memcpy(a.ptr, aa.data(), ma.get_size());
        std::memcpy(b.ptr, bb.data(), mb.get_size());
        std::memset(c.ptr, 0xcd, mc.get_size() + 16);
    } else {
        q.memcpy(a.ptr, aa.data(), ma.get_size()).wait_and_throw();
        q.memcpy(b.ptr, bb.data(), mb.get_size()).wait_and_throw();
        q.memset(c.ptr, 0xcd, mc.get_size() + 16).wait_and_throw();
    }

    auto one = [&](bool execute) {
        const auto a_md = ad(), b_md = bd(), c_md = cd();
        const auto param = attr();
        memory src(a_md, eng, a.ptr), wei(b_md, eng, b.ptr);
        auto d = matmul::primitive_desc(eng, a_md, b_md, c_md, param);
        memory dst(d.dst_desc(), eng, c.ptr);
        auto sp = d.scratchpad_desc();
        if (sp.get_size() != sp_bytes) throw std::runtime_error("inconsistent scratchpad");
        memory tmp(sp, eng, scratch.ptr);
        matmul op(d);
        if (execute)
            op.execute(stream, {{DNNL_ARG_SRC, src},
                                {DNNL_ARG_WEIGHTS, wei},
                                {DNNL_ARG_DST, dst},
                                {DNNL_ARG_SCRATCHPAD, tmp}});
    };
    auto validate = [&] {
        q.wait_and_throw();
        std::vector<float> out(m * n + 4);
        if (cpu)
            std::memcpy(out.data(), c.ptr, mc.get_size() + 16);
        else
            q.memcpy(out.data(), c.ptr, mc.get_size() + 16).wait_and_throw();
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i < m; ++i) {
                int ref = 0;
                for (int p = (i + seed) % 64; p < k; p += 64) ref += av(i, p) * bv(j, p);
                if (out[i + j * m] != ref)
                    throw std::runtime_error("incorrect matmul at " + std::to_string(i) + "," +
                                             std::to_string(j) + " expected " +
                                             std::to_string(ref) + " got " +
                                             std::to_string(out[i + j * m]));
            }
        }
        uint8_t tail[16];
        std::memcpy(tail, out.data() + m * n, sizeof(tail));
        for (uint8_t byte : tail) require(byte == 0xcd, "output overrun");
    };
    one(true);
    validate();
    if (!time) {
        for (int i = 0; i < iterations; ++i) one(true);
        validate();
        return "OK";
    }
    const double memory_ns = median_ns(iterations, [&](int count) {
        for (int i = 0; i < count; ++i) {
            memory src(ma, eng, a.ptr);
        }
    });
    const double primitive_ns = median_ns(iterations, [&](int count) {
        for (int i = 0; i < count; ++i) {
            matmul op(pd);
        }
    });
    const double create_ns = median_ns(iterations, [&](int count) {
        for (int i = 0; i < count; ++i) one(false);
    });
    const double full_ns = median_ns(std::max(4, iterations / 32), [&](int count) {
        for (int i = 0; i < count; ++i) one(true);
        q.wait_and_throw();
    });
    validate();
    const char *dtype = type == dt::f16 ? "f16" : type == dt::bf16 ? "bf16" : "f32";
    std::cout << "shape=" << m << 'x' << k << ':' << k << 'x' << n << " dtype=" << dtype
              << " impl=" << pd.impl_info_str() << " scratch=" << sp_bytes
              << " memory_ns=" << memory_ns << " primitive_ns=" << primitive_ns
              << " setup_ns=" << create_ns << " full_ns=" << full_ns << " check=exact" << std::endl;
    return "OK";
}

int main(int argc, char **argv) try {
    bool cpu = false;
    int count = 1024;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--cpu")
            cpu = true;
        else
            count = std::stoi(arg);
    }
    require(count >= 1 && count <= 1000000, "invalid iteration count");
    std::cout << std::unitbuf << std::fixed << std::setprecision(1);
    const auto ver = dnnl_version();
    std::cout << "oneDNN=" << ver->major << "." << ver->minor << "." << ver->patch
              << " commit=" << (ver->hash ? ver->hash : "") << " iterations=" << count << '\n';
    const auto devices = sycl::device::get_devices(cpu ? sycl::info::device_type::cpu
                                                       : sycl::info::device_type::gpu);
    auto it = std::find_if(devices.begin(), devices.end(), [&](const auto &dev) {
        return cpu || (dev.get_backend() == sycl::backend::ext_oneapi_level_zero &&
                       dev.template get_info<sycl::info::device::name>().find("A750") !=
                           std::string::npos);
    });
    require(it != devices.end(), cpu ? "no SYCL CPU" : "no Level Zero A750");
    const auto device = *it;
    std::cout << "device=" << device.get_info<sycl::info::device::name>() << '\n';
    sycl::context ctx(device);
    sycl::queue q(ctx, device, sycl::property::queue::in_order{});
    auto eng = dnnl::sycl_interop::make_engine(device, ctx);
    memory_tests(eng, q);
    const auto cap = dnnl::get_primitive_cache_capacity();
    require(cap > 0, "use a positive primitive cache capacity for warm timings");
    if (cpu)
        exercise<float>(eng, q, {64, 256, 4}, dt::f32, 1, count, true);
    else {
        for (auto s : {shape{8192, 256, 4}, shape{260, 8192, 4}, shape{64, 2048, 4}})
            exercise<bf16>(eng, q, s, dt::bf16, 1, count, true);
        exercise<sycl::half>(eng, q, {512, 2048, 45}, dt::f16, 1, count, true);
    }
    auto worker = [&](const engine &e, sycl::queue &queue, int seed) {
        if (cpu) return exercise<float>(e, queue, {64, 256, 4}, dt::f32, seed, 4, false);
        return exercise<bf16>(e, queue, {64, 2048, 4}, dt::bf16, seed, 4, false);
    };
    dnnl::set_primitive_cache_capacity(0);
    worker(eng, q, 2);
    dnnl::set_primitive_cache_capacity(16);
    sycl::queue q2(ctx, device, sycl::property::queue::in_order{});
    auto f = std::async(std::launch::async, [&] { return worker(eng, q2, 3); });
    worker(eng, q, 4);
    f.get();
    sycl::context ctx2(device);
    sycl::queue q3(ctx2, device, sycl::property::queue::in_order{});
    auto eng2 = dnnl::sycl_interop::make_engine(device, ctx2);
    worker(eng2, q3, 5);
    dnnl::set_primitive_cache_capacity(cap);
    std::cout << "cache_disable_reenable=ok concurrent_queues=ok separate_context=ok PASS\n";
    return 0;
} catch (const dnnl::error &e) {
    std::cerr << "oneDNN status=" << int(e.status) << " error=" << e.what() << '\n';
    return 1;
} catch (const std::exception &e) {
    std::cerr << "error=" << e.what() << '\n';
    return 1;
}
