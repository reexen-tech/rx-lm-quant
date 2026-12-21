#pragma once

// C++ wrapper for the vendored hash functions

#include <cstddef>
#include <istream>
#include <string>

// returns the SHA-256 digest as a lowercase hex string
std::string hash_sha256_hex(const void * data, size_t len);
std::string hash_sha256_hex(std::istream & input, size_t len);
