#pragma once

#include "v5.cuh"

template <int K>
constexpr auto v6_kernel = v5_kernel<K, true>;
