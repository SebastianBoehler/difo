#pragma once

#include <functional>

namespace dff {
int batch_workers(int batch);
void run_workers(int count, const std::function<void(int)>& work);
}
