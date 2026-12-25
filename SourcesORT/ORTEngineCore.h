//
// ORTEngineCore.h
// 只在启用 ONNX Runtime 的构建里编入（project-ort.yml + NuGet xcframework）。
// 纯 Foundation 接口，Swift 侧通过 Bridging Header 使用。
//

#import <Foundation/Foundation.h>

NS_ASSUME_NONNULL_BEGIN

@interface ORTEngineResult : NSObject
/// 每个输出张量的原始 float32 数据
@property (nonatomic, copy) NSArray<NSData *> *tensors;
/// 每个输出张量的维度
@property (nonatomic, copy) NSArray<NSArray<NSNumber *> *> *shapes;
@end

@interface ORTEngineCore : NSObject

/// 是否成功挂上 Core ML Execution Provider
@property (nonatomic, readonly) BOOL usingCoreML;

/// 模型 metadata 自定义字段 `names` 解析出的类别名（如 body / head）。
/// 读不到或解析失败时为 nil，不影响推理。
@property (nonatomic, readonly, nullable) NSArray<NSString *> *classNames;

- (nullable instancetype)initWithModelPath:(NSString *)modelPath
                                  useCoreML:(BOOL)useCoreML
                                 inputSize:(int)inputSize
                                     error:(NSError **)error;

- (nullable ORTEngineResult *)runWithInput:(NSData *)input
                                     shape:(NSArray<NSNumber *> *)shape
                                     error:(NSError **)error;

@end

NS_ASSUME_NONNULL_END
