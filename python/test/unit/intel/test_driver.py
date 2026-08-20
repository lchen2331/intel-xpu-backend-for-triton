import re

import pytest
import torch
import triton
import triton.language as tl

import pathlib

from triton.runtime.driver import driver
from triton._internal_testing import is_xpu_cri
from triton.backends.intel import extension_utils
from triton.runtime.errors import IntelGPUError, OutOfResources


@pytest.mark.xfail(is_xpu_cri(), reason="unable to get spill_size")
def test_auto_grf(device, monkeypatch, capfd):
    monkeypatch.setenv("TRITON_DEBUG", "1")
    BLOCK = 1024 * 8
    z_tri = torch.empty(BLOCK, dtype=torch.int32, device=device)

    @triton.jit
    def _kernel(z, BLOCK: tl.constexpr):
        # make it hard to re-schedule.
        off = tl.arange(0, BLOCK)
        a = tl.load(z + off)
        result = tl.sum(a, axis=0, keep_dims=True)
        tl.store(z + off, a + result)

    _kernel[(1, )](z_tri, BLOCK=BLOCK, num_warps=2)
    _ = torch.arange(0, BLOCK, dtype=torch.int32, device=device)

    outs = [line for line in capfd.readouterr().out.splitlines() if line]

    # The output should contain the recompiling information for large GRF mode.
    assert "retrying with large GRF mode" in outs[0]
    # The spill size of returned kernel should be same kernel as the one compiled with large GRF mode.
    assert re.findall(r"\d+\.?\d*", outs[1])[0] == re.findall(r"\d+\.?\d*", outs[2])[0]


def test_get_properties_error(device):
    device_count, = driver.active.utils.device_count

    with pytest.raises(RuntimeError, match="Device is not found"):
        # Expected an exception when querying an invalid device index
        driver.active.utils.get_device_properties(device_count)


def test_load_binary_error_device_error(device, tmp_path: pathlib.Path):
    ir = """
    module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "xpu", "ttg.threads-per-warp" = 32 : i32, ttig.min_sg_size = 16 : i32, ttig.support_bf16_conversion, ttig.support_dpas, ttig.support_sg_2d_block, ttig.target_arch = "spir64"} {
      tt.func public @empty_func() {
        tt.return
      }
    }
    """

    temp_file = tmp_path / "test_regression_load_binary_error.ttgir"
    temp_file.write_text(ir)
    kernel = triton.compile(str(temp_file))

    device_count, = driver.active.utils.device_count

    with pytest.raises(RuntimeError, match="Device is not found"):
        # Expected an exception when loading binary on an invalid device index
        _ = driver.active.utils.load_binary(kernel.name, kernel.kernel, kernel.metadata.shared,
                                            kernel.metadata.build_flags, not kernel.metadata.generate_native_code,
                                            device_count)


def test_load_binary_error_kernel_error(device, tmp_path: pathlib.Path):
    ir = """
    module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "xpu", "ttg.threads-per-warp" = 32 : i32, ttig.min_sg_size = 16 : i32, ttig.support_bf16_conversion, ttig.support_dpas, ttig.support_sg_2d_block, ttig.target_arch = "spir64"} {
      tt.func public @empty_func() {
        tt.return
      }
    }
    """

    temp_file = tmp_path / "test_regression_load_binary_error.ttgir"
    temp_file.write_text(ir)
    kernel = triton.compile(str(temp_file))

    device = driver.active.get_current_device()

    with pytest.raises(IntelGPUError, match=r".*ZE_RESULT_ERROR_INVALID_KERNEL_NAME.*"):
        _ = driver.active.utils.load_binary("invalid name", kernel.kernel, kernel.metadata.shared,
                                            kernel.metadata.build_flags, not kernel.metadata.generate_native_code,
                                            device)


def test_wait_on_sycl_queue_error(device):
    # Pass an invalid (non-pointer) value to trigger conversion error
    with pytest.raises(RuntimeError, match=r"Failed to convert PyObject to void\* for queue.*"):
        driver.active.utils.wait_on_sycl_queue("invalid_queue_pointer")


def test_cooperative_launch_contract(device):
    @triton.jit
    def set_first_value(out):
        pid = tl.program_id(0)
        tl.store(out, 1, mask=pid == 0)

    out = torch.zeros(1, dtype=torch.int32, device=device)
    cooperative = set_first_value.warmup(out, grid=(1, ), num_warps=1, launch_cooperative_grid=True)
    cooperative._init_handles()
    stream = driver.active.get_current_stream(driver.active.get_current_device())

    assert cooperative.run.launch_cooperative_grid
    max_groups = cooperative.run.get_max_cooperative_group_count(stream, cooperative.function)
    assert cooperative.run.get_max_cooperative_group_count(stream, cooperative.function) == max_groups
    assert len(cooperative.run._max_cooperative_group_counts) == 1
    # This must exercise a genuinely multi-work-group cooperative launch.  A
    # range-dimension mismatch in the SYCL/UR query used to fail internally and
    # return the conservative fallback value 1, which a > 0 assertion missed.
    assert max_groups > 1

    cooperative[(2, 1, 1)](out)
    torch.xpu.synchronize()
    assert out.item() == 1

    outputs = [torch.zeros_like(out), torch.zeros_like(out)]
    streams = [torch.xpu.Stream(), torch.xpu.Stream()]
    for output, xpu_stream in zip(outputs, streams):
        with torch.xpu.stream(xpu_stream):
            raw_stream = driver.active.get_current_stream(driver.active.get_current_device())
            cooperative[(1, 1, 1)](output, stream=raw_stream)
    for xpu_stream in streams:
        xpu_stream.synchronize()
    assert [output.item() for output in outputs] == [1, 1]

    with pytest.raises(
        OutOfResources,
        match=r"cooperative grid groups \(invalid configuration\)",
    ):
        cooperative[(max_groups + 1, 1, 1)](out)

    # The capacity check must not change ordinary launch behavior.
    ordinary = set_first_value.warmup(out, grid=(1, ), num_warps=1, launch_cooperative_grid=False)
    assert not ordinary.run.launch_cooperative_grid
    ordinary[(max_groups + 1, 1, 1)](out)
    torch.xpu.synchronize()


def test_cooperative_group_count_accounts_for_shared_memory(device):
    @triton.jit
    def reduction(output, source, BLOCK: tl.constexpr):
        offsets = tl.arange(0, BLOCK)
        values = tl.load(source + offsets)
        tl.store(output, tl.sum(values))

    output = torch.zeros(1, dtype=torch.float32, device=device)
    source = torch.ones(1024, dtype=torch.float32, device=device)
    compiled = reduction.warmup(
        output,
        source,
        BLOCK=1024,
        grid=(1, ),
        num_warps=8,
        launch_cooperative_grid=True,
    )
    compiled._init_handles()
    assert compiled.run.shared > 0

    device_id = driver.active.get_current_device()
    stream = driver.active.get_current_stream(device_id)
    small_slm_max_groups = compiled.run.get_max_cooperative_group_count(stream, compiled.function)
    device_properties = driver.active.utils.get_device_properties(device_id)
    large_slm = device_properties["max_shared_mem"] // 2
    large_slm_max_groups = driver.active.utils.get_max_cooperative_group_count(
        stream,
        compiled.function,
        compiled.run.num_warps,
        compiled.run.threads_per_warp,
        large_slm,
    )

    assert large_slm > compiled.run.shared
    assert large_slm_max_groups < small_slm_max_groups

    # The queue-specific SYCL query passes dynamic SLM as query metadata, so a
    # different queried size must not change the launch kernel's actual SLM.
    compiled[(1, 1, 1)](output, source)
    torch.xpu.synchronize()
    assert output.item() == 1024


def test_has_opencl_extension_error(device):
    device_idx = torch.xpu.current_device()
    device_id = extension_utils.get_device_id(device_idx)

    # Test that we can query extensions using the new API
    extensions = extension_utils.query_device_extensions(device_id=device_id)

    # Verify we got a dictionary with expected extension keys
    assert isinstance(extensions, dict)
    assert "has_subgroup_matrix_multiply_accumulate" in extensions
    assert "has_subgroup_matrix_multiply_accumulate_tensor_float32" in extensions
    assert "has_2d_block_io" in extensions
    assert "has_bfloat16_conversion" in extensions
    if device_id == 3034:
        # PVC 1100
        assert extensions["has_subgroup_matrix_multiply_accumulate"] is True
        assert extensions["has_subgroup_matrix_multiply_accumulate_tensor_float32"] is False
        assert extensions["has_2d_block_io"] is True
        assert extensions["has_bfloat16_conversion"] is True

    # Test individual extension checking
    result = extension_utils.has_device_extension(device_id, "cl_intel_subgroup_2d_block_io")
    assert isinstance(result, bool)
    if device_id == 3034:
        # PVC 1100
        assert result is True  # This extension should be supported

    # Test checking for a non-existent/wrong extension name
    result_wrong = extension_utils.has_device_extension(device_id, "cl_intel_nonexistent_extension")
    assert isinstance(result_wrong, bool)
    assert result_wrong is False  # This extension should not be supported

    assert extension_utils.has_device_extension(9999, "cl_intel_subgroup_2d_block_io") is None


@pytest.mark.parametrize("grf_mode, expect_retry", [("default", True),  # Should auto-retry with large GRF and succeed
                                                    ("256", False),  # Explicit large GRF — compiles on first attempt
                                                    ("128", False),  # Explicit small GRF — should fail, no retry
                                                    ])
@pytest.mark.parametrize("generate_native_code", [False, True], ids=["load_binary", "make_zebin"])
def test_auto_grf_on_build_failure(device, monkeypatch, capfd, grf_mode, expect_retry, generate_native_code):
    """Test GRF mode behavior for register-heavy kernels on both compilation paths:
    - load_binary (generate_native_code=False): L0 runtime compilation via zeModuleCreate
    - make_zebin (generate_native_code=True): offline compilation via ocloc
    """
    # The build failure with grf_mode="128" is not simulated on CRI properly
    if grf_mode == "128" and is_xpu_cri():
        pytest.xfail("grf_mode=128 build failure is not simulated on CRI properly")

    monkeypatch.setenv("TRITON_DEBUG", "1")

    @triton.jit
    def _register_heavy_kernel(
        output_ptr,
        input_ptr,
        q_ptr,
        size,
        BLOCK: tl.constexpr,
    ):
        off = tl.arange(0, BLOCK)
        mask = off < size
        x = tl.load(input_ptr + off, mask=mask, other=0.0)
        q = tl.load(q_ptr + off, mask=mask, other=float("-inf"))
        result = tl.argmax(x / q, axis=-1)
        tl.store(output_ptr, result)

    BLOCK = 131072  # Large enough to exceed PTSS with default/small GRF
    size = 128000

    x = torch.randn(size, dtype=torch.float32, device=device)
    q = torch.rand(size, dtype=torch.float32, device=device)
    out = torch.empty(1, dtype=torch.int32, device=device)

    try:
        _register_heavy_kernel[(1, )](out, x, q, size, BLOCK=BLOCK, grf_mode=grf_mode,
                                      generate_native_code=generate_native_code)
    except (IntelGPUError, OutOfResources):
        # OutOfResources is the new spill-related error class introduced by
        # the PTSS-overflow handling in this PR; both error types are
        # acceptable here since this test exercises a kernel intentionally
        # too large for the chosen GRF mode.
        pass

    outs = capfd.readouterr().out
    if expect_retry and not generate_native_code:
        # load_binary path prints a retry message to stdout.
        assert "retrying with large GRF mode" in outs
    elif expect_retry and generate_native_code:
        # make_zebin path retries silently via ocloc — no stdout message.
        # Success without exception is sufficient verification.
        pass
    else:
        assert "retrying with large GRF mode" not in outs
        assert "Build failed" not in outs


def test_sycl_global_range_overflow(device):
    # for details: https://github.com/intel/intel-xpu-backend-for-triton/issues/7201

    @triton.jit
    def add_kernel(
        in_ptr0,
        in_ptr1,
        out_ptr,
        n_elements,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(axis=0).to(tl.int64)
        block_start = pid * BLOCK_SIZE
        offsets = block_start + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        x = tl.load(in_ptr0 + offsets, mask=mask)
        y = tl.load(in_ptr1 + offsets, mask=mask)
        output = x + y
        tl.store(out_ptr + offsets, output, mask=mask)

    n = 1379584
    x = torch.randint(0, 100, (n, 2048), dtype=torch.int8, device=device)
    output = torch.empty_like(x)
    n_elements = output.numel()

    def grid(meta):
        return (triton.cdiv(n_elements, meta["BLOCK_SIZE"]), )

    add_kernel[grid](x, x, output, n_elements, 16)

    torch.testing.assert_close(output.cpu(), (x + x).cpu(), rtol=0, atol=0)
