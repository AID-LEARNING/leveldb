// Stress test comparing LevelDB configurations on identical, seeded workloads.
// Linux only: device I/O is read from /proc/self/io.
//
//   stress_bench --db=DIR [--seek_compaction=0|1] [--bloom_bits=N]
//                [--num=N] [--value_size=N] [--ops=N] [--threads=N]
//                [--cache_mb=N]

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "leveldb/cache.h"
#include "leveldb/db.h"
#include "leveldb/filter_policy.h"
#include "leveldb/iterator.h"
#include "leveldb/write_batch.h"

namespace {

struct Config {
  std::string db;
  bool seek_compaction = true;
  int bloom_bits = -1;
  uint64_t num = 10000000;
  uint64_t ops = 2000000;
  size_t value_size = 400;
  int threads = 8;
  int cache_mb = 64;
};

Config config;
leveldb::DB* db = nullptr;

void Check(const leveldb::Status& status) {
  if (!status.ok()) {
    std::fprintf(stderr, "leveldb: %s\n", status.ToString().c_str());
    std::exit(1);
  }
}

// Present keys are even and absent ones odd, so a miss falls inside the key
// range of the files instead of being rejected by their bounds.
std::string Key(uint64_t index, bool present = true) {
  char buffer[32];
  std::snprintf(buffer, sizeof(buffer), "key:%016llu",
                static_cast<unsigned long long>(index * 2 + (present ? 0 : 1)));
  return buffer;
}

// Half random, half constant: compresses to about 50%.
std::string Value(std::mt19937_64& random) {
  std::string value(config.value_size, 'x');
  for (size_t i = 0; i + 8 <= value.size() / 2; i += 8) {
    const uint64_t bits = random();
    std::memcpy(&value[i], &bits, 8);
  }
  return value;
}

// 90% of the accesses go to 10% of the keys, scattered over the key space.
uint64_t SkewedIndex(std::mt19937_64& random) {
  const uint64_t hot = std::max<uint64_t>(config.num / 10, 1);
  if (random() % 10 == 0) return random() % config.num;
  return (random() % hot) * 2654435761ULL % config.num;
}

uint64_t ProcIo(const char* field) {
  std::FILE* file = std::fopen("/proc/self/io", "r");
  if (file == nullptr) return 0;
  char name[64];
  unsigned long long value = 0;
  uint64_t result = 0;
  while (std::fscanf(file, "%63s %llu", name, &value) == 2) {
    if (std::strcmp(name, field) == 0) result = value;
  }
  std::fclose(file);
  return result;
}

struct DbStats {
  double compaction_written_mb = 0;
  std::string files_per_level;
};

DbStats ReadDbStats() {
  DbStats result;
  std::string text;
  db->GetProperty("leveldb.stats", &text);
  for (size_t start = 0; start < text.size();) {
    size_t end = text.find('\n', start);
    if (end == std::string::npos) end = text.size();
    int level, files;
    double size, seconds, read, written;
    if (std::sscanf(text.substr(start, end - start).c_str(),
                    "%d %d %lf %lf %lf %lf", &level, &files, &size, &seconds,
                    &read, &written) == 6) {
      result.compaction_written_mb += written;
    }
    start = end + 1;
  }
  for (int level = 0; level < 7; level++) {
    std::string files = "0";
    db->GetProperty("leveldb.num-files-at-level" + std::to_string(level),
                    &files);
    result.files_per_level += (level == 0 ? "" : "/") + files;
  }
  return result;
}

// Runs `ops` operations split over `threads` threads and prints one CSV line.
void Phase(const char* name, uint64_t ops, int threads,
           const std::function<void(std::mt19937_64&, uint64_t)>& operation) {
  using Clock = std::chrono::steady_clock;
  std::vector<std::vector<float>> latencies(threads);
  const DbStats before = ReadDbStats();
  const uint64_t read_before = ProcIo("read_bytes:");
  const uint64_t write_before = ProcIo("write_bytes:");
  const auto start = Clock::now();

  std::vector<std::thread> workers;
  for (int t = 0; t < threads; t++) {
    workers.emplace_back([&, t] {
      std::mt19937_64 random(std::hash<std::string>()(name) + t);
      const uint64_t count = ops / threads;
      latencies[t].reserve(count);
      for (uint64_t i = 0; i < count; i++) {
        const auto begin = Clock::now();
        operation(random, i * threads + t);
        latencies[t].push_back(
            std::chrono::duration<float, std::micro>(Clock::now() - begin)
                .count());
      }
    });
  }
  for (std::thread& worker : workers) worker.join();

  const double seconds =
      std::chrono::duration<double>(Clock::now() - start).count();
  std::vector<float> all;
  for (const auto& part : latencies) {
    all.insert(all.end(), part.begin(), part.end());
  }
  std::sort(all.begin(), all.end());
  auto percentile = [&](double p) {
    return all.empty() ? 0.0f : all[static_cast<size_t>(p * (all.size() - 1))];
  };
  const DbStats after = ReadDbStats();
  std::printf("%s,%zu,%.1f,%.0f,%.1f,%.1f,%.1f,%.0f,%.0f,%.0f,%.0f,%s\n", name,
              all.size(), seconds, all.size() / seconds, percentile(0.5),
              percentile(0.99), percentile(0.999), percentile(1.0),
              (ProcIo("read_bytes:") - read_before) / 1048576.0,
              (ProcIo("write_bytes:") - write_before) / 1048576.0,
              after.compaction_written_mb - before.compaction_written_mb,
              after.files_per_level.c_str());
  std::fflush(stdout);
}

// Returns once no compaction has written anything for 10 seconds.
void Settle() {
  const auto start = std::chrono::steady_clock::now();
  double last = -1;
  uint64_t last_bytes = 0;
  for (int quiet = 0; quiet < 10;) {
    std::this_thread::sleep_for(std::chrono::seconds(1));
    const double written = ReadDbStats().compaction_written_mb;
    const uint64_t bytes = ProcIo("write_bytes:");
    quiet = (written == last && bytes - last_bytes < 1048576) ? quiet + 1 : 0;
    last = written;
    last_bytes = bytes;
  }
  std::printf("# settled in %.0f s, levels %s\n",
              std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                            start)
                  .count(),
              ReadDbStats().files_per_level.c_str());
}

bool Flag(const char* argument, const char* name, std::string* value) {
  const size_t length = std::strlen(name);
  if (std::strncmp(argument, name, length) != 0 || argument[length] != '=') {
    return false;
  }
  *value = argument + length + 1;
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  for (int i = 1; i < argc; i++) {
    std::string value;
    if (Flag(argv[i], "--db", &value)) {
      config.db = value;
    } else if (Flag(argv[i], "--seek_compaction", &value)) {
      config.seek_compaction = value != "0";
    } else if (Flag(argv[i], "--bloom_bits", &value)) {
      config.bloom_bits = std::atoi(value.c_str());
    } else if (Flag(argv[i], "--num", &value)) {
      config.num = std::strtoull(value.c_str(), nullptr, 10);
    } else if (Flag(argv[i], "--ops", &value)) {
      config.ops = std::strtoull(value.c_str(), nullptr, 10);
    } else if (Flag(argv[i], "--value_size", &value)) {
      config.value_size = std::strtoull(value.c_str(), nullptr, 10);
    } else if (Flag(argv[i], "--threads", &value)) {
      config.threads = std::atoi(value.c_str());
    } else if (Flag(argv[i], "--cache_mb", &value)) {
      config.cache_mb = std::atoi(value.c_str());
    } else {
      std::fprintf(stderr, "unknown argument: %s\n", argv[i]);
      return 1;
    }
  }
  if (config.db.empty() || config.num == 0 || config.threads < 1) {
    std::fprintf(stderr, "--db, --num and --threads are required\n");
    return 1;
  }

  std::unique_ptr<leveldb::Cache> cache(
      leveldb::NewLRUCache(static_cast<size_t>(config.cache_mb) << 20));
  std::unique_ptr<const leveldb::FilterPolicy> filter(
      config.bloom_bits > 0 ? leveldb::NewBloomFilterPolicy(config.bloom_bits)
                            : nullptr);
  leveldb::Options options;
  options.create_if_missing = true;
  options.error_if_exists = true;
  options.block_cache = cache.get();
  options.filter_policy = filter.get();
  options.seek_compaction = config.seek_compaction;
  // Keeps every index and filter block resident.
  options.max_open_files = 10000;
  Check(leveldb::DB::Open(options, config.db, &db));

  std::printf(
      "# seek_compaction=%d bloom_bits=%d num=%llu value_size=%zu ops=%llu "
      "threads=%d cache_mb=%d\n",
      config.seek_compaction, config.bloom_bits,
      static_cast<unsigned long long>(config.num), config.value_size,
      static_cast<unsigned long long>(config.ops), config.threads,
      config.cache_mb);
  std::printf(
      "phase,ops,seconds,ops_per_s,p50_us,p99_us,p999_us,max_us,disk_read_mb,"
      "disk_write_mb,compaction_write_mb,files_per_level\n");

  // Multiplying by a number coprime with num visits every key once, shuffled.
  uint64_t stride = 2654435761ULL % config.num;
  auto gcd = [](uint64_t a, uint64_t b) {
    while (b != 0) {
      const uint64_t r = a % b;
      a = b;
      b = r;
    }
    return a;
  };
  while (gcd(stride, config.num) != 1) stride++;
  Phase("fill", config.num, 4, [&](std::mt19937_64& random, uint64_t i) {
    Check(db->Put({}, Key(i % config.num * stride % config.num), Value(random)));
  });
  Settle();

  // Leaves recent versions in the upper levels, as a live database would.
  Phase("overwrite", config.num / 5, 4,
        [](std::mt19937_64& random, uint64_t) {
          Check(db->Put({}, Key(random() % config.num), Value(random)));
        });
  Settle();

  auto get = [](uint64_t index, bool present) {
    std::string value;
    const leveldb::Status status = db->Get({}, Key(index, present), &value);
    if (present) {
      Check(status);
    } else if (!status.IsNotFound()) {
      std::fprintf(stderr, "absent key was found or read failed\n");
      std::exit(1);
    }
  };
  // Several rounds show the transient while compactions react to the reads.
  for (const char* name : {"read_uniform_1", "read_uniform_2",
                           "read_uniform_3"}) {
    Phase(name, config.ops, config.threads,
          [&](std::mt19937_64& random, uint64_t) {
            get(random() % config.num, true);
          });
  }
  Phase("read_skewed", config.ops, config.threads,
        [&](std::mt19937_64& random, uint64_t) {
          get(SkewedIndex(random), true);
        });
  Phase("read_missing", config.ops, config.threads,
        [&](std::mt19937_64& random, uint64_t) {
          get(random() % config.num, false);
        });
  Phase("scan_50", config.ops / 20, config.threads,
        [](std::mt19937_64& random, uint64_t) {
          std::unique_ptr<leveldb::Iterator> it(db->NewIterator({}));
          it->Seek(Key(random() % config.num));
          for (int n = 0; n < 50 && it->Valid(); n++) it->Next();
          Check(it->status());
        });
  auto mixed = [&](const char* name, unsigned write_percent) {
    Phase(name, config.ops, config.threads,
          [&, write_percent](std::mt19937_64& random, uint64_t) {
            if (random() % 100 < write_percent) {
              Check(db->Put({}, Key(SkewedIndex(random)), Value(random)));
            } else {
              get(SkewedIndex(random), true);
            }
          });
  };
  mixed("mixed_95r_5w", 5);
  mixed("mixed_50r_50w", 50);
  Settle();
  Phase("read_after_writes", config.ops, config.threads,
        [&](std::mt19937_64& random, uint64_t) {
          get(random() % config.num, true);
        });

  delete db;
  return 0;
}
