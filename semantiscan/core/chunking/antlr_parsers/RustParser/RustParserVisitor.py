# Generated from /av/data/repos/semantiscan/grammars/RustParser.g4 by ANTLR 4.13.2
from antlr4 import *
if "." in __name__:
    from .RustParser import RustParser
else:
    from RustParser import RustParser

# This class defines a complete generic visitor for a parse tree produced by RustParser.

class RustParserVisitor(ParseTreeVisitor):

    # Visit a parse tree produced by RustParser#crate.
    def visitCrate(self, ctx:RustParser.CrateContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#macroInvocation.
    def visitMacroInvocation(self, ctx:RustParser.MacroInvocationContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#delimTokenTree.
    def visitDelimTokenTree(self, ctx:RustParser.DelimTokenTreeContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#tokenTree.
    def visitTokenTree(self, ctx:RustParser.TokenTreeContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#tokenTreeToken.
    def visitTokenTreeToken(self, ctx:RustParser.TokenTreeTokenContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#macroInvocationSemi.
    def visitMacroInvocationSemi(self, ctx:RustParser.MacroInvocationSemiContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#macroRulesDefinition.
    def visitMacroRulesDefinition(self, ctx:RustParser.MacroRulesDefinitionContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#macroRulesDef.
    def visitMacroRulesDef(self, ctx:RustParser.MacroRulesDefContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#macroRules.
    def visitMacroRules(self, ctx:RustParser.MacroRulesContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#macroRule.
    def visitMacroRule(self, ctx:RustParser.MacroRuleContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#macroMatcher.
    def visitMacroMatcher(self, ctx:RustParser.MacroMatcherContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#macroMatch.
    def visitMacroMatch(self, ctx:RustParser.MacroMatchContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#macroMatchToken.
    def visitMacroMatchToken(self, ctx:RustParser.MacroMatchTokenContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#macroFragSpec.
    def visitMacroFragSpec(self, ctx:RustParser.MacroFragSpecContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#macroRepSep.
    def visitMacroRepSep(self, ctx:RustParser.MacroRepSepContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#macroRepOp.
    def visitMacroRepOp(self, ctx:RustParser.MacroRepOpContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#macroTranscriber.
    def visitMacroTranscriber(self, ctx:RustParser.MacroTranscriberContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#item.
    def visitItem(self, ctx:RustParser.ItemContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#visItem.
    def visitVisItem(self, ctx:RustParser.VisItemContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#macroItem.
    def visitMacroItem(self, ctx:RustParser.MacroItemContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#module.
    def visitModule(self, ctx:RustParser.ModuleContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#externCrate.
    def visitExternCrate(self, ctx:RustParser.ExternCrateContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#crateRef.
    def visitCrateRef(self, ctx:RustParser.CrateRefContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#asClause.
    def visitAsClause(self, ctx:RustParser.AsClauseContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#useDeclaration.
    def visitUseDeclaration(self, ctx:RustParser.UseDeclarationContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#useTree.
    def visitUseTree(self, ctx:RustParser.UseTreeContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#function_.
    def visitFunction_(self, ctx:RustParser.Function_Context):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#functionQualifiers.
    def visitFunctionQualifiers(self, ctx:RustParser.FunctionQualifiersContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#abi.
    def visitAbi(self, ctx:RustParser.AbiContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#functionParameters.
    def visitFunctionParameters(self, ctx:RustParser.FunctionParametersContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#selfParam.
    def visitSelfParam(self, ctx:RustParser.SelfParamContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#shorthandSelf.
    def visitShorthandSelf(self, ctx:RustParser.ShorthandSelfContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#typedSelf.
    def visitTypedSelf(self, ctx:RustParser.TypedSelfContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#functionParam.
    def visitFunctionParam(self, ctx:RustParser.FunctionParamContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#functionParamPattern.
    def visitFunctionParamPattern(self, ctx:RustParser.FunctionParamPatternContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#functionReturnType.
    def visitFunctionReturnType(self, ctx:RustParser.FunctionReturnTypeContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#typeAlias.
    def visitTypeAlias(self, ctx:RustParser.TypeAliasContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#struct_.
    def visitStruct_(self, ctx:RustParser.Struct_Context):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#structStruct.
    def visitStructStruct(self, ctx:RustParser.StructStructContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#tupleStruct.
    def visitTupleStruct(self, ctx:RustParser.TupleStructContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#structFields.
    def visitStructFields(self, ctx:RustParser.StructFieldsContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#structField.
    def visitStructField(self, ctx:RustParser.StructFieldContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#tupleFields.
    def visitTupleFields(self, ctx:RustParser.TupleFieldsContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#tupleField.
    def visitTupleField(self, ctx:RustParser.TupleFieldContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#enumeration.
    def visitEnumeration(self, ctx:RustParser.EnumerationContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#enumItems.
    def visitEnumItems(self, ctx:RustParser.EnumItemsContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#enumItem.
    def visitEnumItem(self, ctx:RustParser.EnumItemContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#enumItemTuple.
    def visitEnumItemTuple(self, ctx:RustParser.EnumItemTupleContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#enumItemStruct.
    def visitEnumItemStruct(self, ctx:RustParser.EnumItemStructContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#enumItemDiscriminant.
    def visitEnumItemDiscriminant(self, ctx:RustParser.EnumItemDiscriminantContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#union_.
    def visitUnion_(self, ctx:RustParser.Union_Context):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#constantItem.
    def visitConstantItem(self, ctx:RustParser.ConstantItemContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#staticItem.
    def visitStaticItem(self, ctx:RustParser.StaticItemContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#trait_.
    def visitTrait_(self, ctx:RustParser.Trait_Context):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#implementation.
    def visitImplementation(self, ctx:RustParser.ImplementationContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#inherentImpl.
    def visitInherentImpl(self, ctx:RustParser.InherentImplContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#traitImpl.
    def visitTraitImpl(self, ctx:RustParser.TraitImplContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#externBlock.
    def visitExternBlock(self, ctx:RustParser.ExternBlockContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#externalItem.
    def visitExternalItem(self, ctx:RustParser.ExternalItemContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#genericParams.
    def visitGenericParams(self, ctx:RustParser.GenericParamsContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#genericParam.
    def visitGenericParam(self, ctx:RustParser.GenericParamContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#lifetimeParam.
    def visitLifetimeParam(self, ctx:RustParser.LifetimeParamContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#typeParam.
    def visitTypeParam(self, ctx:RustParser.TypeParamContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#constParam.
    def visitConstParam(self, ctx:RustParser.ConstParamContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#whereClause.
    def visitWhereClause(self, ctx:RustParser.WhereClauseContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#whereClauseItem.
    def visitWhereClauseItem(self, ctx:RustParser.WhereClauseItemContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#lifetimeWhereClauseItem.
    def visitLifetimeWhereClauseItem(self, ctx:RustParser.LifetimeWhereClauseItemContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#typeBoundWhereClauseItem.
    def visitTypeBoundWhereClauseItem(self, ctx:RustParser.TypeBoundWhereClauseItemContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#forLifetimes.
    def visitForLifetimes(self, ctx:RustParser.ForLifetimesContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#associatedItem.
    def visitAssociatedItem(self, ctx:RustParser.AssociatedItemContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#innerAttribute.
    def visitInnerAttribute(self, ctx:RustParser.InnerAttributeContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#outerAttribute.
    def visitOuterAttribute(self, ctx:RustParser.OuterAttributeContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#attr.
    def visitAttr(self, ctx:RustParser.AttrContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#attrInput.
    def visitAttrInput(self, ctx:RustParser.AttrInputContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#statement.
    def visitStatement(self, ctx:RustParser.StatementContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#letStatement.
    def visitLetStatement(self, ctx:RustParser.LetStatementContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#expressionStatement.
    def visitExpressionStatement(self, ctx:RustParser.ExpressionStatementContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#TypeCastExpression.
    def visitTypeCastExpression(self, ctx:RustParser.TypeCastExpressionContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#PathExpression_.
    def visitPathExpression_(self, ctx:RustParser.PathExpression_Context):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#TupleExpression.
    def visitTupleExpression(self, ctx:RustParser.TupleExpressionContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#IndexExpression.
    def visitIndexExpression(self, ctx:RustParser.IndexExpressionContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#RangeExpression.
    def visitRangeExpression(self, ctx:RustParser.RangeExpressionContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#MacroInvocationAsExpression.
    def visitMacroInvocationAsExpression(self, ctx:RustParser.MacroInvocationAsExpressionContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#ReturnExpression.
    def visitReturnExpression(self, ctx:RustParser.ReturnExpressionContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#AwaitExpression.
    def visitAwaitExpression(self, ctx:RustParser.AwaitExpressionContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#ErrorPropagationExpression.
    def visitErrorPropagationExpression(self, ctx:RustParser.ErrorPropagationExpressionContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#ContinueExpression.
    def visitContinueExpression(self, ctx:RustParser.ContinueExpressionContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#AssignmentExpression.
    def visitAssignmentExpression(self, ctx:RustParser.AssignmentExpressionContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#MethodCallExpression.
    def visitMethodCallExpression(self, ctx:RustParser.MethodCallExpressionContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#LiteralExpression_.
    def visitLiteralExpression_(self, ctx:RustParser.LiteralExpression_Context):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#StructExpression_.
    def visitStructExpression_(self, ctx:RustParser.StructExpression_Context):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#TupleIndexingExpression.
    def visitTupleIndexingExpression(self, ctx:RustParser.TupleIndexingExpressionContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#NegationExpression.
    def visitNegationExpression(self, ctx:RustParser.NegationExpressionContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#CallExpression.
    def visitCallExpression(self, ctx:RustParser.CallExpressionContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#LazyBooleanExpression.
    def visitLazyBooleanExpression(self, ctx:RustParser.LazyBooleanExpressionContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#DereferenceExpression.
    def visitDereferenceExpression(self, ctx:RustParser.DereferenceExpressionContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#ExpressionWithBlock_.
    def visitExpressionWithBlock_(self, ctx:RustParser.ExpressionWithBlock_Context):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#GroupedExpression.
    def visitGroupedExpression(self, ctx:RustParser.GroupedExpressionContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#BreakExpression.
    def visitBreakExpression(self, ctx:RustParser.BreakExpressionContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#ArithmeticOrLogicalExpression.
    def visitArithmeticOrLogicalExpression(self, ctx:RustParser.ArithmeticOrLogicalExpressionContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#FieldExpression.
    def visitFieldExpression(self, ctx:RustParser.FieldExpressionContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#EnumerationVariantExpression_.
    def visitEnumerationVariantExpression_(self, ctx:RustParser.EnumerationVariantExpression_Context):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#ComparisonExpression.
    def visitComparisonExpression(self, ctx:RustParser.ComparisonExpressionContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#AttributedExpression.
    def visitAttributedExpression(self, ctx:RustParser.AttributedExpressionContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#BorrowExpression.
    def visitBorrowExpression(self, ctx:RustParser.BorrowExpressionContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#CompoundAssignmentExpression.
    def visitCompoundAssignmentExpression(self, ctx:RustParser.CompoundAssignmentExpressionContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#ClosureExpression_.
    def visitClosureExpression_(self, ctx:RustParser.ClosureExpression_Context):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#ArrayExpression.
    def visitArrayExpression(self, ctx:RustParser.ArrayExpressionContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#comparisonOperator.
    def visitComparisonOperator(self, ctx:RustParser.ComparisonOperatorContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#compoundAssignOperator.
    def visitCompoundAssignOperator(self, ctx:RustParser.CompoundAssignOperatorContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#expressionWithBlock.
    def visitExpressionWithBlock(self, ctx:RustParser.ExpressionWithBlockContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#literalExpression.
    def visitLiteralExpression(self, ctx:RustParser.LiteralExpressionContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#pathExpression.
    def visitPathExpression(self, ctx:RustParser.PathExpressionContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#blockExpression.
    def visitBlockExpression(self, ctx:RustParser.BlockExpressionContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#statements.
    def visitStatements(self, ctx:RustParser.StatementsContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#asyncBlockExpression.
    def visitAsyncBlockExpression(self, ctx:RustParser.AsyncBlockExpressionContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#unsafeBlockExpression.
    def visitUnsafeBlockExpression(self, ctx:RustParser.UnsafeBlockExpressionContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#arrayElements.
    def visitArrayElements(self, ctx:RustParser.ArrayElementsContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#tupleElements.
    def visitTupleElements(self, ctx:RustParser.TupleElementsContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#tupleIndex.
    def visitTupleIndex(self, ctx:RustParser.TupleIndexContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#structExpression.
    def visitStructExpression(self, ctx:RustParser.StructExpressionContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#structExprStruct.
    def visitStructExprStruct(self, ctx:RustParser.StructExprStructContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#structExprFields.
    def visitStructExprFields(self, ctx:RustParser.StructExprFieldsContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#structExprField.
    def visitStructExprField(self, ctx:RustParser.StructExprFieldContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#structBase.
    def visitStructBase(self, ctx:RustParser.StructBaseContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#structExprTuple.
    def visitStructExprTuple(self, ctx:RustParser.StructExprTupleContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#structExprUnit.
    def visitStructExprUnit(self, ctx:RustParser.StructExprUnitContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#enumerationVariantExpression.
    def visitEnumerationVariantExpression(self, ctx:RustParser.EnumerationVariantExpressionContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#enumExprStruct.
    def visitEnumExprStruct(self, ctx:RustParser.EnumExprStructContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#enumExprFields.
    def visitEnumExprFields(self, ctx:RustParser.EnumExprFieldsContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#enumExprField.
    def visitEnumExprField(self, ctx:RustParser.EnumExprFieldContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#enumExprTuple.
    def visitEnumExprTuple(self, ctx:RustParser.EnumExprTupleContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#enumExprFieldless.
    def visitEnumExprFieldless(self, ctx:RustParser.EnumExprFieldlessContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#callParams.
    def visitCallParams(self, ctx:RustParser.CallParamsContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#closureExpression.
    def visitClosureExpression(self, ctx:RustParser.ClosureExpressionContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#closureParameters.
    def visitClosureParameters(self, ctx:RustParser.ClosureParametersContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#closureParam.
    def visitClosureParam(self, ctx:RustParser.ClosureParamContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#loopExpression.
    def visitLoopExpression(self, ctx:RustParser.LoopExpressionContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#infiniteLoopExpression.
    def visitInfiniteLoopExpression(self, ctx:RustParser.InfiniteLoopExpressionContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#predicateLoopExpression.
    def visitPredicateLoopExpression(self, ctx:RustParser.PredicateLoopExpressionContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#predicatePatternLoopExpression.
    def visitPredicatePatternLoopExpression(self, ctx:RustParser.PredicatePatternLoopExpressionContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#iteratorLoopExpression.
    def visitIteratorLoopExpression(self, ctx:RustParser.IteratorLoopExpressionContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#loopLabel.
    def visitLoopLabel(self, ctx:RustParser.LoopLabelContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#ifExpression.
    def visitIfExpression(self, ctx:RustParser.IfExpressionContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#ifLetExpression.
    def visitIfLetExpression(self, ctx:RustParser.IfLetExpressionContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#matchExpression.
    def visitMatchExpression(self, ctx:RustParser.MatchExpressionContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#matchArms.
    def visitMatchArms(self, ctx:RustParser.MatchArmsContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#matchArmExpression.
    def visitMatchArmExpression(self, ctx:RustParser.MatchArmExpressionContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#matchArm.
    def visitMatchArm(self, ctx:RustParser.MatchArmContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#matchArmGuard.
    def visitMatchArmGuard(self, ctx:RustParser.MatchArmGuardContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#pattern.
    def visitPattern(self, ctx:RustParser.PatternContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#patternNoTopAlt.
    def visitPatternNoTopAlt(self, ctx:RustParser.PatternNoTopAltContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#patternWithoutRange.
    def visitPatternWithoutRange(self, ctx:RustParser.PatternWithoutRangeContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#literalPattern.
    def visitLiteralPattern(self, ctx:RustParser.LiteralPatternContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#identifierPattern.
    def visitIdentifierPattern(self, ctx:RustParser.IdentifierPatternContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#wildcardPattern.
    def visitWildcardPattern(self, ctx:RustParser.WildcardPatternContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#restPattern.
    def visitRestPattern(self, ctx:RustParser.RestPatternContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#InclusiveRangePattern.
    def visitInclusiveRangePattern(self, ctx:RustParser.InclusiveRangePatternContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#HalfOpenRangePattern.
    def visitHalfOpenRangePattern(self, ctx:RustParser.HalfOpenRangePatternContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#ObsoleteRangePattern.
    def visitObsoleteRangePattern(self, ctx:RustParser.ObsoleteRangePatternContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#rangePatternBound.
    def visitRangePatternBound(self, ctx:RustParser.RangePatternBoundContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#referencePattern.
    def visitReferencePattern(self, ctx:RustParser.ReferencePatternContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#structPattern.
    def visitStructPattern(self, ctx:RustParser.StructPatternContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#structPatternElements.
    def visitStructPatternElements(self, ctx:RustParser.StructPatternElementsContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#structPatternFields.
    def visitStructPatternFields(self, ctx:RustParser.StructPatternFieldsContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#structPatternField.
    def visitStructPatternField(self, ctx:RustParser.StructPatternFieldContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#structPatternEtCetera.
    def visitStructPatternEtCetera(self, ctx:RustParser.StructPatternEtCeteraContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#tupleStructPattern.
    def visitTupleStructPattern(self, ctx:RustParser.TupleStructPatternContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#tupleStructItems.
    def visitTupleStructItems(self, ctx:RustParser.TupleStructItemsContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#tuplePattern.
    def visitTuplePattern(self, ctx:RustParser.TuplePatternContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#tuplePatternItems.
    def visitTuplePatternItems(self, ctx:RustParser.TuplePatternItemsContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#groupedPattern.
    def visitGroupedPattern(self, ctx:RustParser.GroupedPatternContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#slicePattern.
    def visitSlicePattern(self, ctx:RustParser.SlicePatternContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#slicePatternItems.
    def visitSlicePatternItems(self, ctx:RustParser.SlicePatternItemsContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#pathPattern.
    def visitPathPattern(self, ctx:RustParser.PathPatternContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#type_.
    def visitType_(self, ctx:RustParser.Type_Context):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#typeNoBounds.
    def visitTypeNoBounds(self, ctx:RustParser.TypeNoBoundsContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#parenthesizedType.
    def visitParenthesizedType(self, ctx:RustParser.ParenthesizedTypeContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#neverType.
    def visitNeverType(self, ctx:RustParser.NeverTypeContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#tupleType.
    def visitTupleType(self, ctx:RustParser.TupleTypeContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#arrayType.
    def visitArrayType(self, ctx:RustParser.ArrayTypeContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#sliceType.
    def visitSliceType(self, ctx:RustParser.SliceTypeContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#referenceType.
    def visitReferenceType(self, ctx:RustParser.ReferenceTypeContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#rawPointerType.
    def visitRawPointerType(self, ctx:RustParser.RawPointerTypeContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#bareFunctionType.
    def visitBareFunctionType(self, ctx:RustParser.BareFunctionTypeContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#functionTypeQualifiers.
    def visitFunctionTypeQualifiers(self, ctx:RustParser.FunctionTypeQualifiersContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#bareFunctionReturnType.
    def visitBareFunctionReturnType(self, ctx:RustParser.BareFunctionReturnTypeContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#functionParametersMaybeNamedVariadic.
    def visitFunctionParametersMaybeNamedVariadic(self, ctx:RustParser.FunctionParametersMaybeNamedVariadicContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#maybeNamedFunctionParameters.
    def visitMaybeNamedFunctionParameters(self, ctx:RustParser.MaybeNamedFunctionParametersContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#maybeNamedParam.
    def visitMaybeNamedParam(self, ctx:RustParser.MaybeNamedParamContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#maybeNamedFunctionParametersVariadic.
    def visitMaybeNamedFunctionParametersVariadic(self, ctx:RustParser.MaybeNamedFunctionParametersVariadicContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#traitObjectType.
    def visitTraitObjectType(self, ctx:RustParser.TraitObjectTypeContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#traitObjectTypeOneBound.
    def visitTraitObjectTypeOneBound(self, ctx:RustParser.TraitObjectTypeOneBoundContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#implTraitType.
    def visitImplTraitType(self, ctx:RustParser.ImplTraitTypeContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#implTraitTypeOneBound.
    def visitImplTraitTypeOneBound(self, ctx:RustParser.ImplTraitTypeOneBoundContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#inferredType.
    def visitInferredType(self, ctx:RustParser.InferredTypeContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#typeParamBounds.
    def visitTypeParamBounds(self, ctx:RustParser.TypeParamBoundsContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#typeParamBound.
    def visitTypeParamBound(self, ctx:RustParser.TypeParamBoundContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#traitBound.
    def visitTraitBound(self, ctx:RustParser.TraitBoundContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#lifetimeBounds.
    def visitLifetimeBounds(self, ctx:RustParser.LifetimeBoundsContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#lifetime.
    def visitLifetime(self, ctx:RustParser.LifetimeContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#simplePath.
    def visitSimplePath(self, ctx:RustParser.SimplePathContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#simplePathSegment.
    def visitSimplePathSegment(self, ctx:RustParser.SimplePathSegmentContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#pathInExpression.
    def visitPathInExpression(self, ctx:RustParser.PathInExpressionContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#pathExprSegment.
    def visitPathExprSegment(self, ctx:RustParser.PathExprSegmentContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#pathIdentSegment.
    def visitPathIdentSegment(self, ctx:RustParser.PathIdentSegmentContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#genericArgs.
    def visitGenericArgs(self, ctx:RustParser.GenericArgsContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#genericArg.
    def visitGenericArg(self, ctx:RustParser.GenericArgContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#genericArgsConst.
    def visitGenericArgsConst(self, ctx:RustParser.GenericArgsConstContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#genericArgsLifetimes.
    def visitGenericArgsLifetimes(self, ctx:RustParser.GenericArgsLifetimesContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#genericArgsTypes.
    def visitGenericArgsTypes(self, ctx:RustParser.GenericArgsTypesContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#genericArgsBindings.
    def visitGenericArgsBindings(self, ctx:RustParser.GenericArgsBindingsContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#genericArgsBinding.
    def visitGenericArgsBinding(self, ctx:RustParser.GenericArgsBindingContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#qualifiedPathInExpression.
    def visitQualifiedPathInExpression(self, ctx:RustParser.QualifiedPathInExpressionContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#qualifiedPathType.
    def visitQualifiedPathType(self, ctx:RustParser.QualifiedPathTypeContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#qualifiedPathInType.
    def visitQualifiedPathInType(self, ctx:RustParser.QualifiedPathInTypeContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#typePath.
    def visitTypePath(self, ctx:RustParser.TypePathContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#typePathSegment.
    def visitTypePathSegment(self, ctx:RustParser.TypePathSegmentContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#typePathFn.
    def visitTypePathFn(self, ctx:RustParser.TypePathFnContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#typePathInputs.
    def visitTypePathInputs(self, ctx:RustParser.TypePathInputsContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#visibility.
    def visitVisibility(self, ctx:RustParser.VisibilityContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#identifier.
    def visitIdentifier(self, ctx:RustParser.IdentifierContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#keyword.
    def visitKeyword(self, ctx:RustParser.KeywordContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#macroIdentifierLikeToken.
    def visitMacroIdentifierLikeToken(self, ctx:RustParser.MacroIdentifierLikeTokenContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#macroLiteralToken.
    def visitMacroLiteralToken(self, ctx:RustParser.MacroLiteralTokenContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#macroPunctuationToken.
    def visitMacroPunctuationToken(self, ctx:RustParser.MacroPunctuationTokenContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#shl.
    def visitShl(self, ctx:RustParser.ShlContext):
        return self.visitChildren(ctx)


    # Visit a parse tree produced by RustParser#shr.
    def visitShr(self, ctx:RustParser.ShrContext):
        return self.visitChildren(ctx)



del RustParser