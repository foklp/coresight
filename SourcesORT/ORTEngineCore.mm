//
// ORTEngineCore.mm
// 用 ONNX Runtime C API 直接跑原版 320x320 fp32 ONNX。
// 优先启用 Core ML EP（头文件来自 NuGet xcframework 的 Headers/，不可用时退回 dlsym 探测），
// Core ML EP 建图失败或不可用时自动退回 CPU。
//

#import "ORTEngineCore.h"
#import "ORTHeader.h"
#include <dlfcn.h>
#include <stdlib.h>

@implementation ORTEngineResult
@end

/// 解析 metadata 的 `names` 字段：兼容 `['body', 'head']`、`["body", "head"]`
/// 以及 ultralytics 有时导出的 `{0: 'body', 1: 'head'}` 形式，按逗号切分后取每段的名字部分。
/// 解析不出内容时返回空数组（调用方按「未知」处理）。
static NSArray<NSString *> *ORTParseClassNames(NSString *text) {
    if (text.length == 0) { return @[]; }
    NSCharacterSet *trimSet = [NSCharacterSet characterSetWithCharactersInString:@" \t\r\n[]{}()'\""];
    NSMutableArray<NSString *> *names = [NSMutableArray array];
    for (NSString *piece in [text componentsSeparatedByString:@","]) {
        NSString *item = piece;
        // `{0: 'body'}` → 取冒号后的名字
        NSRange colon = [item rangeOfString:@":" options:NSBackwardsSearch];
        if (colon.location != NSNotFound) {
            item = [item substringFromIndex:colon.location + 1];
        }
        item = [item stringByTrimmingCharactersInSet:trimSet];
        if (item.length > 0) { [names addObject:item]; }
    }
    return [names copy];
}

@interface ORTEngineCore () {
    const OrtApi *_api;
    OrtEnv *_env;
    OrtSessionOptions *_options;
    OrtSession *_session;
    OrtMemoryInfo *_memoryInfo;
    OrtAllocator *_allocator;
    NSArray<NSString *> *_inputNames;
    NSArray<NSString *> *_outputNames;
    NSArray<NSString *> *_classNames;
    BOOL _usingCoreML;
    int _inputSize;
}
@end

@implementation ORTEngineCore

@synthesize usingCoreML = _usingCoreML;
@synthesize classNames = _classNames;

- (void)dealloc {
    if (_api && _session) { _api->ReleaseSession(_session); }
    if (_api && _options) { _api->ReleaseSessionOptions(_options); }
    if (_api && _memoryInfo) { _api->ReleaseMemoryInfo(_memoryInfo); }
    if (_api && _env) { _api->ReleaseEnv(_env); }
}

- (BOOL)setError:(NSError **)error message:(NSString *)message {
    if (error) {
        *error = [NSError errorWithDomain:@"ORTEngine"
                                     code:1
                                 userInfo:@{NSLocalizedDescriptionKey: message ?: @"ONNX Runtime 错误"}];
    }
    return NO;
}

- (BOOL)checkStatus:(OrtStatus *)status error:(NSError **)error {
    if (!status) { return YES; }
    NSString *message = @"ONNX Runtime 返回未知错误";
    if (_api) {
        const char *raw = _api->GetErrorMessage(status);
        if (raw) { message = [NSString stringWithUTF8String:raw]; }
        _api->ReleaseStatus(status);
    }
    return [self setError:error message:message];
}

/// Core ML EP 的模型编译缓存目录：固定在 Caches/coreml-cache-<inputSize>，避免每次启动往 tmp 里写几百 MB。
- (NSString *)coreMLCacheDirectory {
    NSArray<NSURL *> *dirs = [[NSFileManager defaultManager] URLsForDirectory:NSCachesDirectory
                                                                   inDomains:NSUserDomainMask];
    NSURL *base = dirs.firstObject;
    if (!base) {
        base = [NSURL fileURLWithPath:NSTemporaryDirectory() isDirectory:YES];
    }
    NSURL *dir = [base URLByAppendingPathComponent:
        [NSString stringWithFormat:@"coreml-cache-%d", _inputSize] isDirectory:YES];
    [[NSFileManager defaultManager] createDirectoryAtPath:dir.path
                              withIntermediateDirectories:YES
                                               attributes:nil
                                                    error:NULL];
    return dir.path;
}

/// 用通用 provider options API 挂 Core ML EP，返回是否成功。
- (BOOL)appendCoreMLProviderWithCacheDirectory {
    NSString *cacheDir = [self coreMLCacheDirectory];
    const char *keys[] = {"ModelCacheDirectory"};
    const char *vals[] = {cacheDir.UTF8String};
    OrtStatus *status = _api->SessionOptionsAppendExecutionProvider(_options, "CoreML", keys, vals, 1);
    if (!status) {
        NSLog(@"[ORT] 已启用 Core ML EP，编译缓存 %@", cacheDir);
        return YES;
    }
    const char *raw = _api->GetErrorMessage(status);
    NSLog(@"[ORT] Core ML provider options 设置失败: %s", raw ? raw : "unknown");
    _api->ReleaseStatus(status);
    return NO;
}

- (BOOL)createSessionForModelPath:(NSString *)modelPath
                          tryCoreML:(BOOL)tryCoreML
                              error:(NSError **)error {
    OrtStatus *status = _api->CreateSessionOptions(&_options);
    if (![self checkStatus:status error:error]) { return NO; }

    _api->SetIntraOpNumThreads(_options, 2);
    _api->SetSessionGraphOptimizationLevel(_options, ORT_ENABLE_ALL);
    _usingCoreML = NO;

    if (tryCoreML) {
        if ([self appendCoreMLProviderWithCacheDirectory]) {
            _usingCoreML = YES;
        } else {
            // 退回旧 flags 调用（不带 provider options，缓存目录由 ORT 自己挑）
            OrtStatus *epStatus = NULL;
#ifdef ORT_HAS_COREML_HEADER
            epStatus = OrtSessionOptionsAppendExecutionProvider_CoreML(_options, 0);
#else
            typedef OrtStatus *(ORT_API_CALL *AppendCoreMLFn)(OrtSessionOptions *, uint32_t);
            AppendCoreMLFn appendCoreML =
                (AppendCoreMLFn)dlsym(RTLD_DEFAULT, "OrtSessionOptionsAppendExecutionProvider_CoreML");
            if (appendCoreML) {
                epStatus = appendCoreML(_options, 0);
            } else {
                NSLog(@"[ORT] 该 onnxruntime 构建不含 Core ML EP，使用 CPU");
            }
#endif
            if (epStatus) {
                const char *raw = _api->GetErrorMessage(epStatus);
                NSLog(@"[ORT] Core ML EP 启用失败，退回 CPU: %s", raw ? raw : "unknown");
                _api->ReleaseStatus(epStatus);
            } else {
                _usingCoreML = YES;
                NSLog(@"[ORT] 已启用 Core ML Execution Provider");
            }
        }
    }

    status = _api->CreateSession(_env, modelPath.fileSystemRepresentation, _options, &_session);
    if (status) {
        const char *raw = _api->GetErrorMessage(status);
        NSString *message = raw ? [NSString stringWithUTF8String:raw] : @"ONNX Runtime CreateSession 失败";
        _api->ReleaseStatus(status);
        NSLog(@"[ORT] CreateSession 失败 (tryCoreML=%d): %@", tryCoreML, message);
        if (_session) { _api->ReleaseSession(_session); _session = NULL; }
        if (_options) { _api->ReleaseSessionOptions(_options); _options = NULL; }
        _usingCoreML = NO;
        if (tryCoreML) {
            // Core ML EP 分区/构图失败时退回纯 CPU 再试一次
            return [self createSessionForModelPath:modelPath tryCoreML:NO error:error];
        }
        [self setError:error message:message];
        return NO;
    }
    return YES;
}

/// 读模型自定义 metadata 的 `names` 字段（OrtSessionGetModelMetadata + OrtModelMetadataLookupCustomMetadataMap）。
/// 任何一步失败都返回 nil，不抛异常、不影响推理。
- (nullable NSArray<NSString *> *)loadClassNames {
    OrtModelMetadata *metadata = NULL;
    OrtStatus *status = _api->SessionGetModelMetadata(_session, &metadata);
    if (status) {
        _api->ReleaseStatus(status);
        return nil;
    }
    if (!metadata) { return nil; }

    char *raw = NULL;
    status = _api->ModelMetadataLookupCustomMetadataMap(metadata, _allocator, "names", &raw);
    _api->ReleaseModelMetadata(metadata);
    if (status) {
        _api->ReleaseStatus(status);
        return nil;
    }
    if (!raw) { return nil; }

    NSString *text = [NSString stringWithUTF8String:raw];
    _allocator->Free(_allocator, raw);
    if (text.length == 0) { return nil; }

    NSArray<NSString *> *names = ORTParseClassNames(text);
    if (names.count == 0) {
        NSLog(@"[ORT] metadata names 解析为空: %@", text);
        return nil;
    }
    NSLog(@"[ORT] metadata names = %@（%lu 类）", names, (unsigned long)names.count);
    return names;
}

- (nullable instancetype)initWithModelPath:(NSString *)modelPath
                                  useCoreML:(BOOL)useCoreML
                                 inputSize:(int)inputSize
                                     error:(NSError **)error {
    self = [super init];
    if (!self) { return nil; }

    _inputSize = inputSize > 0 ? inputSize : 320;
    _api = OrtGetApiBase()->GetApi(ORT_API_VERSION);
    if (!_api) {
        [self setError:error message:@"ONNX Runtime API 版本不匹配，请检查 NuGet 版本与头文件是否一致"];
        return nil;
    }

    OrtStatus *status = _api->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "yolo-ios", &_env);
    if (![self checkStatus:status error:error]) { return nil; }

    if (![self createSessionForModelPath:modelPath tryCoreML:useCoreML error:error]) {
        return nil;
    }

    // 1.31+：GetAllocatorWithDefaultOptions 改为 out 参数并返回 OrtStatus*
    OrtAllocator *allocator = NULL;
    status = _api->GetAllocatorWithDefaultOptions(&allocator);
    if (![self checkStatus:status error:error]) { return nil; }
    _allocator = allocator;

    size_t inputCount = 0;
    status = _api->SessionGetInputCount(_session, &inputCount);
    if (![self checkStatus:status error:error]) { return nil; }

    NSMutableArray<NSString *> *inputs = [NSMutableArray arrayWithCapacity:inputCount];
    for (size_t i = 0; i < inputCount; i++) {
        char *name = NULL;
        if (_api->SessionGetInputName(_session, i, _allocator, &name) == NULL && name) {
            [inputs addObject:[NSString stringWithUTF8String:name]];
            _allocator->Free(_allocator, name);
        }
    }
    _inputNames = [inputs copy];

    size_t outputCount = 0;
    status = _api->SessionGetOutputCount(_session, &outputCount);
    if (![self checkStatus:status error:error]) { return nil; }

    NSMutableArray<NSString *> *outputs = [NSMutableArray arrayWithCapacity:outputCount];
    for (size_t i = 0; i < outputCount; i++) {
        char *name = NULL;
        if (_api->SessionGetOutputName(_session, i, _allocator, &name) == NULL && name) {
            [outputs addObject:[NSString stringWithUTF8String:name]];
            _allocator->Free(_allocator, name);
        }
    }
    _outputNames = [outputs copy];

    status = _api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &_memoryInfo);
    if (![self checkStatus:status error:error]) { return nil; }

    if (_inputNames.count == 0 || _outputNames.count == 0) {
        [self setError:error message:@"模型没有输入/输出"];
        return nil;
    }

    // 类别数与类别名：读不到就是 nil，解码器按输出通道数兜底判定头部类型。
    _classNames = [self loadClassNames];
    return self;
}

- (nullable ORTEngineResult *)runWithInput:(NSData *)input
                                     shape:(NSArray<NSNumber *> *)shape
                                     error:(NSError **)error {
    if (!_session || !_memoryInfo) {
        [self setError:error message:@"ONNX Runtime 会话未就绪"];
        return nil;
    }

    NSMutableData *inputBuffer = [input mutableCopy];
    if (!inputBuffer) {
        [self setError:error message:@"输入数据为空"];
        return nil;
    }

    int64_t dims[4] = {1, 3, 320, 320};
    size_t dimCount = MIN(shape.count, (NSUInteger)4);
    for (size_t i = 0; i < dimCount; i++) {
        dims[i] = shape[i].longLongValue;
    }

    OrtValue *inputTensor = NULL;
    OrtStatus *status = _api->CreateTensorWithDataAsOrtValue(
        _memoryInfo,
        inputBuffer.mutableBytes,
        inputBuffer.length,
        dims,
        dimCount,
        ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
        &inputTensor
    );
    if (![self checkStatus:status error:error]) { return nil; }

    NSUInteger outCount = _outputNames.count;
    const char **outputNames = (const char **)calloc(outCount, sizeof(char *));
    OrtValue **outputs = (OrtValue **)calloc(outCount, sizeof(OrtValue *));
    for (NSUInteger i = 0; i < outCount; i++) {
        outputNames[i] = _outputNames[i].UTF8String;
    }
    const char *inputName = _inputNames.firstObject.UTF8String;

    status = _api->Run(_session, NULL, &inputName, &inputTensor, 1, outputNames, outCount, outputs);
    _api->ReleaseValue(inputTensor);

    if (![self checkStatus:status error:error]) {
        free(outputNames);
        free(outputs);
        return nil;
    }

    NSMutableArray<NSData *> *tensors = [NSMutableArray arrayWithCapacity:outCount];
    NSMutableArray<NSArray<NSNumber *> *> *shapes = [NSMutableArray arrayWithCapacity:outCount];

    for (NSUInteger i = 0; i < outCount; i++) {
        if (!outputs[i]) { continue; }

        OrtTensorTypeAndShapeInfo *info = NULL;
        if (_api->GetTensorTypeAndShape(outputs[i], &info) != NULL) {
            _api->ReleaseValue(outputs[i]);
            continue;
        }

        ONNXTensorElementDataType type = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
        _api->GetTensorElementType(info, &type);

        size_t rank = 0;
        _api->GetDimensionsCount(info, &rank);
        int64_t *outDims = (int64_t *)calloc(rank, sizeof(int64_t));
        _api->GetDimensions(info, outDims, rank);

        size_t elementCount = 0;
        _api->GetTensorShapeElementCount(info, &elementCount);

        NSMutableArray<NSNumber *> *dimNumbers = [NSMutableArray arrayWithCapacity:rank];
        for (size_t d = 0; d < rank; d++) {
            [dimNumbers addObject:@(outDims[d])];
        }
        free(outDims);

        if (type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
            void *raw = NULL;
            if (_api->GetTensorMutableData(outputs[i], &raw) == NULL && raw) {
                [tensors addObject:[NSData dataWithBytes:raw length:elementCount * sizeof(float)]];
                [shapes addObject:dimNumbers];
            }
        } else {
            NSLog(@"[ORT] 输出 %lu 类型不是 float32，已跳过", (unsigned long)i);
        }

        _api->ReleaseTensorTypeAndShapeInfo(info);
        _api->ReleaseValue(outputs[i]);
    }

    free(outputNames);
    free(outputs);

    if (tensors.count == 0) {
        [self setError:error message:@"ONNX Runtime 没有 float32 输出"];
        return nil;
    }

    ORTEngineResult *result = [[ORTEngineResult alloc] init];
    result.tensors = tensors;
    result.shapes = shapes;
    return result;
}

@end
