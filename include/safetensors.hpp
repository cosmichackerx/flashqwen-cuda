#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace flashqwen {

struct TensorInfo {
    std::string dtype;            // "F16", "BF16", "F32"
    std::vector<int64_t> shape;
    uint64_t data_begin = 0;      // Relative to payload start (8 + header_len)
    uint64_t data_end = 0;

    uint64_t nbytes() const { return data_end - data_begin; }
    uint64_t numel() const {
        uint64_t p = 1;
        for (int64_t d : shape) p *= static_cast<uint64_t>(d);
        return p;
    }
};

/// Zero-copy POSIX mmap loader for Hugging Face `.safetensors` files.
/// No Python, no libtorch, no protobuf dependencies.
class SafeTensorsFile {
public:
    explicit SafeTensorsFile(const std::string& path) : path_(path) {
        fd_ = ::open(path.c_str(), O_RDONLY);
        if (fd_ < 0) {
            std::fprintf(stderr, "[safetensors] failed to open %s\n", path.c_str());
            std::exit(EXIT_FAILURE);
        }
        struct stat st {};
        if (::fstat(fd_, &st) != 0) {
            std::fprintf(stderr, "[safetensors] fstat failed for %s\n", path.c_str());
            std::exit(EXIT_FAILURE);
        }
        file_size_ = static_cast<size_t>(st.st_size);
        if (file_size_ < 8) {
            std::fprintf(stderr, "[safetensors] file too small: %s\n", path.c_str());
            std::exit(EXIT_FAILURE);
        }
        base_ = static_cast<const uint8_t*>(
            ::mmap(nullptr, file_size_, PROT_READ, MAP_PRIVATE, fd_, 0)
        );
        if (base_ == MAP_FAILED) {
            std::fprintf(stderr, "[safetensors] mmap failed for %s\n", path.c_str());
            std::exit(EXIT_FAILURE);
        }
        uint64_t header_len = 0;
        std::memcpy(&header_len, base_, 8);
        if (8 + header_len > file_size_) {
            std::fprintf(stderr, "[safetensors] corrupt header length in %s\n", path.c_str());
            std::exit(EXIT_FAILURE);
        }
        payload_ = base_ + 8 + header_len;
        std::string header(reinterpret_cast<const char*>(base_ + 8), header_len);
        parse_header(header);
    }

    ~SafeTensorsFile() {
        if (base_ && base_ != MAP_FAILED) ::munmap(const_cast<uint8_t*>(base_), file_size_);
        if (fd_ >= 0) ::close(fd_);
    }

    SafeTensorsFile(const SafeTensorsFile&) = delete;
    SafeTensorsFile& operator=(const SafeTensorsFile&) = delete;

    bool has(const std::string& name) const {
        return tensors_.find(name) != tensors_.end();
    }

    const TensorInfo& info(const std::string& name) const {
        auto it = tensors_.find(name);
        if (it == tensors_.end()) {
            std::fprintf(stderr, "[safetensors] missing tensor '%s' in %s\n", name.c_str(), path_.c_str());
            std::exit(EXIT_FAILURE);
        }
        return it->second;
    }

    const void* raw_ptr(const std::string& name) const {
        const TensorInfo& ti = info(name);
        return payload_ + ti.data_begin;
    }

    size_t num_tensors() const { return tensors_.size(); }
    size_t file_size() const { return file_size_; }

private:
    static void skip_ws(const std::string& s, size_t& i) {
        while (i < s.size() && (s[i] == ' ' || s[i] == '\n' || s[i] == '\r' || s[i] == '\t')) ++i;
    }

    static std::string parse_string(const std::string& s, size_t& i) {
        skip_ws(s, i);
        if (i >= s.size() || s[i] != '"') return "";
        ++i;
        std::string out;
        while (i < s.size() && s[i] != '"') {
            if (s[i] == '\\' && i + 1 < s.size()) {
                ++i;
                out.push_back(s[i++]);
            } else {
                out.push_back(s[i++]);
            }
        }
        if (i < s.size()) ++i;
        return out;
    }

    static int64_t parse_int(const std::string& s, size_t& i) {
        skip_ws(s, i);
        bool neg = false;
        if (i < s.size() && s[i] == '-') { neg = true; ++i; }
        int64_t v = 0;
        while (i < s.size() && s[i] >= '0' && s[i] <= '9') {
            v = v * 10 + (s[i++] - '0');
        }
        return neg ? -v : v;
    }

    void skip_value(const std::string& s, size_t& i) {
        skip_ws(s, i);
        if (i >= s.size()) return;
        if (s[i] == '"') {
            (void)parse_string(s, i);
        } else if (s[i] == '{') {
            int depth = 0;
            bool in_str = false;
            while (i < s.size()) {
                char c = s[i++];
                if (in_str) {
                    if (c == '\\') ++i;
                    else if (c == '"') in_str = false;
                } else {
                    if (c == '"') in_str = true;
                    else if (c == '{') ++depth;
                    else if (c == '}' && --depth == 0) break;
                }
            }
        } else if (s[i] == '[') {
            int depth = 0;
            bool in_str = false;
            while (i < s.size()) {
                char c = s[i++];
                if (in_str) {
                    if (c == '\\') ++i;
                    else if (c == '"') in_str = false;
                } else {
                    if (c == '"') in_str = true;
                    else if (c == '[') ++depth;
                    else if (c == ']' && --depth == 0) break;
                }
            }
        } else {
            while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']') ++i;
        }
    }

    void parse_header(const std::string& s) {
        size_t i = 0;
        skip_ws(s, i);
        if (i >= s.size() || s[i] != '{') {
            std::fprintf(stderr, "[safetensors] invalid JSON header\n");
            std::exit(EXIT_FAILURE);
        }
        ++i;
        while (i < s.size()) {
            skip_ws(s, i);
            if (i >= s.size() || s[i] == '}') break;
            if (s[i] == ',') { ++i; continue; }
            std::string key = parse_string(s, i);
            skip_ws(s, i);
            if (i < s.size() && s[i] == ':') ++i;
            skip_ws(s, i);
            if (key == "__metadata__" || i >= s.size() || s[i] != '{') {
                skip_value(s, i);
                continue;
            }
            ++i; // enter tensor object
            TensorInfo ti;
            while (i < s.size()) {
                skip_ws(s, i);
                if (i >= s.size() || s[i] == '}') { ++i; break; }
                if (s[i] == ',') { ++i; continue; }
                std::string field = parse_string(s, i);
                skip_ws(s, i);
                if (i < s.size() && s[i] == ':') ++i;
                skip_ws(s, i);
                if (field == "dtype") {
                    ti.dtype = parse_string(s, i);
                } else if (field == "shape" && s[i] == '[') {
                    ++i;
                    while (i < s.size()) {
                        skip_ws(s, i);
                        if (s[i] == ']') { ++i; break; }
                        if (s[i] == ',') { ++i; continue; }
                        ti.shape.push_back(parse_int(s, i));
                    }
                } else if (field == "data_offsets" && s[i] == '[') {
                    ++i;
                    ti.data_begin = static_cast<uint64_t>(parse_int(s, i));
                    skip_ws(s, i);
                    if (i < s.size() && s[i] == ',') ++i;
                    ti.data_end = static_cast<uint64_t>(parse_int(s, i));
                    while (i < s.size() && s[i] != ']') ++i;
                    if (i < s.size()) ++i;
                } else {
                    skip_value(s, i);
                }
            }
            tensors_.emplace(std::move(key), std::move(ti));
        }
    }

    std::string path_;
    int fd_ = -1;
    size_t file_size_ = 0;
    const uint8_t* base_ = nullptr;
    const uint8_t* payload_ = nullptr;
    std::unordered_map<std::string, TensorInfo> tensors_;
};

} // namespace flashqwen
